"""The four commanders. Each is a small language model that reads what is going on around its tank and says which rule of its coach counts now.
Its driver carries that out."""
import collections
import json
import math
import re
import time
import urllib.error
import urllib.request

import numpy as np

import tactics
from sim import ATTACK, CLOSEST, CRATE_NEAR, EMPTY, FOE_EMPTY, FOE_FAR, FOE_LOADED, FOE_NEAR, GRAB, HELPLESS, HIDE, MANY_LEFT, ONE_LEFT, WEAPON, facts

OLLAMA = 'http://127.0.0.1:11500'

# Any Ollama tag works here, and so does a Hugging Face GGUF: 'hf.co/<user>/<repo>:<quant>'.
ROSTER = [
    {'name': 'QWEN', 'model': 'qwen3:0.6b', 'label': 'Qwen3 0.6B', 'coach': 'Qwen3 4B'},
    {'name': 'GEMMA', 'model': 'gemma3:1b', 'label': 'Gemma 3 1B', 'coach': 'Gemma 3 4B'},
    {'name': 'LLAMA', 'model': 'llama3.2:1b-instruct-q4_K_M', 'label': 'Llama 3.2 1B', 'coach': 'Llama 3.2 3B'},
    {'name': 'DEEPSEEK', 'model': 'deepseek-r1:1.5b', 'label': 'DeepSeek-R1 1.5B', 'coach': 'DeepSeek-R1 8B'},
]
WEAPONS = ['', 'laser', 'gatling', 'missile', 'bomb']  # in the order sim.py numbers them


def look(a, i, rules, e=0):
    """What commander i reads about its tank in game e, only as much as its rules ask about. Also which rule counts, and for every rule
    what it means right now: [what the driver has to do, its target], and that in words."""
    true, power = np.zeros(len(tactics.IF), np.bool_), a.power[e]
    foe, helpless, crate = facts(a.dist[e], a.tank[e], a.alive[e], power, a.shell[e], a.own[e], a.kind[e], a.item[e], i, true)
    asks, name = {c for *when, _ in rules for c in when}, lambda j: ROSTER[j]['name']
    kind = WEAPONS[int(a.item[e, crate, 2])] if crate >= 0 else 'none'
    told = [f"Gun: {WEAPONS[power[i]] or ('empty' if true[EMPTY] else 'loaded')}",
            f'Closest enemy: {name(foe)}' + (', near' if true[FOE_NEAR] else ', far') * bool(asks & {FOE_NEAR, FOE_FAR})
            + (', cannot shoot' if true[FOE_EMPTY] else ', can shoot') * bool(asks & {FOE_EMPTY, FOE_LOADED})]
    if any(order == HELPLESS for *_, order in rules):
        told.append(f"Cannot shoot: {name(helpless) if helpless >= 0 else 'nobody'}")
    if CRATE_NEAR in asks:
        told.append(f"Weapon nearby: {kind if true[CRATE_NEAR] else 'none'}")
    if any(order == WEAPON and CRATE_NEAR not in when for *when, order in rules):
        told.append(f'Closest weapon: {kind}')
    if asks & {ONE_LEFT, MANY_LEFT}:
        told.append(f'Enemies left: {a.alive[e].sum() - 1}')
    can = {CLOSEST: True, HELPLESS: helpless >= 0, WEAPON: crate >= 0}
    counts = next(n for n, (x, y, order) in enumerate(rules) if true[x] and true[y] and can.get(order, True))
    means = []
    for *_, order in rules:
        if order == WEAPON and crate >= 0:
            means.append(((GRAB, crate), f'get {kind}'))
        elif order in (CLOSEST, HELPLESS, WEAPON):  # what cannot be carried out becomes the closest enemy
            target = helpless if order == HELPLESS and helpless >= 0 else foe
            means.append(((ATTACK, target), f'attack {name(target)}'))
        else:
            means.append(((HIDE, 0), 'hide'))
    return '\n'.join(told) + '\nRule #', counts, means


def brief(rules, examples):
    """The same start for every question. Ollama reads it once and keeps it, so all of this costs nothing per order.
    Models this small follow examples far better than instructions, and a text to carry on far better than a chat."""
    return ('You command a tank in a maze battle against three other tanks. Your driver steers, dodges and shoots. You choose what the driver goes for.\n'
            'These are the rules of your coach. The first one that fits counts.\n' + tactics.say(rules) + '\n\n'
            + ''.join(f'{told}{n + 1}: {tactics.DO[rules[n][2]]}\n\n' for told, n in examples))


def post(path, body, timeout=30):
    request = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {'content-type': 'application/json'})
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:  # what is wrong, such as too little memory, stands in the answer
        raise OSError(json.load(error).get('error', error)) from None


def write_on(i, text, timeout=30, options={}, **more):
    """Has model i carry on a text, as it is, without the chat around it. The window and the threads must be the same for every request:
    Ollama loads the model all over again when they change."""
    return json.load(post('/api/generate', {'model': ROSTER[i]['model'], 'prompt': text, 'raw': True, 'stream': False,
                                            'options': {'num_ctx': 2048, 'num_thread': 3, **options}, **more}, timeout))


def likely(token, words):
    """How likely the model finds each word, judging by its candidates for one token. That is often just a start ("DE"), which is enough."""
    p = dict.fromkeys(words, 0.0)
    for t in token['top_logprobs']:
        start = t['token'].strip().lower()
        fits = [w for w in words if start and w.lower().startswith(start)]
        if len(fits) == 1:
            p[fits[0]] += math.exp(t['logprob'])
    total = sum(p.values())
    return {w: v / total for w, v in p.items()} if total else {}


def ask(i, briefing, told, rules, timeout=30):
    """Model i writes on after "Rule #". The next thing it writes is the number of the rule that counts.
    Returns how likely it finds each rule, or nothing when it gave no clear answer, and the seconds it took."""
    started = time.perf_counter()
    try:
        tokens = write_on(i, briefing + told, timeout, {'num_predict': 1, 'temperature': 0}, logprobs=True, top_logprobs=20).get('logprobs', [])
    except OSError:  # too slow, or Ollama stumbled: no order this time, and it is asked again in a moment
        tokens = []
    chances = likely(tokens[0], [str(n + 1) for n in range(len(rules))]) if tokens else {}
    return [round(p, 3) for p in chances.values()], time.perf_counter() - started


# Trash talk. A tank that is knocked out has nothing left to command, so it says what it thinks of that, and so does the winner.
HITS = ['shot {}', 'hit {} with a laser', 'hit {} with a gatling gun', 'hit {} with a missile', 'hit {} with a bomb', 'hit {} with a bomb']  # by weapon
SCENE = 'Four robot tanks fight in a maze: QWEN, GEMMA, LLAMA and DEEPSEEK. After every round they trash-talk each other, one short and funny line each.\n\n'
# By how it ended for the speaker. A model leans on what was said under its own name, and DeepSeek more than it should,
# so most of these are DEEPSEEK's: with only two to choose from it said the same thing every other round.
LINES = {
    'won': [
        ('DEEPSEEK won. DEEPSEEK shot QWEN. DEEPSEEK shot GEMMA.', 'QWEN and GEMMA, thanks for the target practice.'),
        ('QWEN won. QWEN hit LLAMA with a laser.', 'LLAMA never saw my laser coming. Next!'),
        ('DEEPSEEK won. DEEPSEEK hit QWEN with a bomb.', 'Boom! They are still sweeping up QWEN.'),
        ('DEEPSEEK won. DEEPSEEK shot GEMMA off a wall.', 'Did you skip geometry class, GEMMA?'),
        ('DEEPSEEK won. DEEPSEEK hit LLAMA with a missile.', 'I would say good game, LLAMA, but only one of us was playing.'),
        ('DEEPSEEK won. DEEPSEEK hit GEMMA with a gatling gun.', 'Fifteen reasons to stay home, GEMMA.'),
    ],
    'lost': [
        ('DEEPSEEK lost. QWEN shot DEEPSEEK.', 'Lucky shot, QWEN. Sleep with one eye open.'),
        ('DEEPSEEK lost. DEEPSEEK shot LLAMA. GEMMA hit DEEPSEEK with a missile.', 'A missile, GEMMA? Fight me fair, coward.'),
        ('DEEPSEEK lost. LLAMA hit DEEPSEEK with a gatling gun.', 'Fifteen bullets for one tank, LLAMA? I am flattered.'),
        ('GEMMA lost. GEMMA shot LLAMA. QWEN shot GEMMA.', 'At least I took LLAMA with me. You are next, QWEN.'),
        ('DEEPSEEK lost. QWEN shot DEEPSEEK off a wall.', 'The wall did all the work, QWEN.'),
        ('DEEPSEEK lost. LLAMA hit DEEPSEEK with a laser.', 'Real tanks do not need a laser, LLAMA.'),
        ('DEEPSEEK lost. GEMMA hit DEEPSEEK with a bomb.', 'I was only parking there, GEMMA!'),
    ],
    'beat itself': [
        ('DEEPSEEK lost. DEEPSEEK shot itself.', 'That wall betrayed me. I demand a rematch.'),
        ('DEEPSEEK lost. DEEPSEEK hit itself with a missile.', 'My own missile fell in love with me. Can you blame it?'),
        ('DEEPSEEK lost. DEEPSEEK shot LLAMA. DEEPSEEK shot itself.', 'Nobody here is good enough to beat me except me.'),
        ('GEMMA lost. GEMMA hit itself with a bomb.', 'It was a tactical explosion. You would not understand.'),
    ],
}


known = set()  # the beginnings that a model has read
lately = [collections.deque(maxlen=5) for _ in ROSTER]  # what each of them said, without the names


def rehearse(i, how):
    """The beginning of the trash talk. Model i reads it on its own the first time, because Falcon can only go on from where it stopped
    reading once. Without this stop it reads all of it again for every line."""
    start = SCENE + ''.join(f'{told} {told.split()[0]} says: "{said}"\n' for told, said in LINES[how])
    if (i, how) not in known:
        write_on(i, start, options={'num_predict': 1})
        known.add((i, how))
    return start


def react(i, won, hits):
    """One line from model i about its round, given every hit in it as (victim, killer, weapon, bounces)."""
    name = lambda j: ROSTER[j]['name']
    news = f"{name(i)} {'won' if won else 'lost'}."
    for victim, killer, kind, bounces in hits:
        if i in (victim, killer):
            wall = ' off a wall' if bounces and kind <= 2 and victim != killer else ''
            news += f" {name(killer)} {HITS[kind].format('itself' if victim == killer else name(victim))}{wall}."
    start = rehearse(i, 'won' if won else 'beat itself' if 'itself' in news else 'lost')
    for _ in range(3):  # the smallest ones, DeepSeek above all, often break off after a word or two, or say the same thing again
        said = write_on(i, start + f'{news} {name(i)} says: "', options={
            'num_predict': 32, 'stop': ['"', '\n', '”'], 'temperature': 0.9, 'min_p': 0.05,
            'repeat_last_n': 400, 'repeat_penalty': 1, 'presence_penalty': 1, 'frequency_penalty': 0.3,  # or they just repeat an example
        })['response']
        said = re.match(r'(.*[.!?])?', re.sub(r'["“”*_#]', '', said).strip())[0]  # whole sentences only
        plain = re.sub('|'.join(r['name'] for r in ROSTER), '', said)
        if len(said) > 14 and plain not in lately[i]:
            break
    lately[i].append(plain)
    return said
