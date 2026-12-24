"""The six commanders. Each is a small language model that gives its own tank orders; driver.npz carries them out."""
import collections
import json
import math
import re
import time
import urllib.error
import urllib.request

from sim import ATTACK, GRAB, HIDE, HZ, ITEMS, TANKS, shots, way

OLLAMA = 'http://127.0.0.1:11500'

# Any Ollama tag works here, and so does a Hugging Face GGUF: 'hf.co/<user>/<repo>:<quant>'.
ROSTER = [
    {'name': 'QWEN', 'model': 'qwen3:0.6b', 'label': 'Qwen3 0.6B'},
    {'name': 'GEMMA', 'model': 'gemma3:1b', 'label': 'Gemma 3 1B'},
    {'name': 'LLAMA', 'model': 'llama3.2:1b-instruct-q4_K_M', 'label': 'Llama 3.2 1B'},
    {'name': 'DEEPSEEK', 'model': 'deepseek-r1:1.5b', 'label': 'DeepSeek-R1 1.5B'},
    {'name': 'FALCON', 'model': 'hf.co/tiiuae/Falcon-H1-0.5B-Instruct-GGUF:Q4_K_M', 'label': 'Falcon-H1 0.5B',
     'order': (2, 7, 12, 4, 0, 11, 15, 14, 5, 9, 10, 6, 3, 8, 1, 13)},  # of the examples: it follows them better this way, 83 times out of 100 instead of 73
    {'name': 'MINICPM', 'model': 'hf.co/openbmb/MiniCPM5-1B-GGUF:Q4_K_M', 'label': 'MiniCPM5 1B'},
]
WEAPONS = ['', 'laser', 'gatling', 'missile', 'bomb']  # in the order sim.py numbers them


def report(gun, closest, others, weapon):
    return f'Gun: {gun}\nClosest enemy: {closest}\nOther enemies: {others}\nWeapon nearby: {weapon}\nOrder:'


def look(a, i):
    """What commander i is told, and what each order it can give means to its driver."""
    tank, item, power, dist = a.tank[0], a.item[0], a.power[0], a.dist[0]
    away = lambda thing: way(dist, tank[i, 0], tank[i, 1], thing[0], thing[1])
    foes = sorted((j for j in range(TANKS) if j != i and a.alive[0, j]), key=lambda j: away(tank[j]))
    crates = [] if power[i] else sorted((k for k in range(ITEMS) if item[k, 2]), key=lambda k: away(item[k]))
    names, kinds = [ROSTER[j]['name'] for j in foes], [WEAPONS[int(item[k, 2])] for k in crates]
    orders = {f'attack {name}': (ATTACK, j) for name, j in zip(names, foes)} | {'hide': (HIDE, 0)}
    for kind, k in zip(kinds, crates):
        orders.setdefault(f'get {kind}', (GRAB, k))  # the closest of its kind
    near = crates and away(item[crates[0]]) < away(tank[foes[0]])  # nobody is closer than the weapon
    gun = WEAPONS[power[i]] or ('empty' if shots(a.shell[0], a.own[0], a.kind[0], i)[0] > HZ else 'loaded')
    return report(gun, names[0], ', '.join(names[1:]) or 'none', kinds[0] if near else 'none'), orders


# Everything a commander knows about its job. The rules are the ones that won the most rounds when tried out with these drivers.
# Models this small follow examples far better than instructions, and a text to carry on far better than a chat.
RULES = '''You command a tank in a maze battle against five other tanks. Your driver steers, dodges and shoots. You choose what the driver goes for.
Gun loaded, or a weapon in the gun: attack the closest enemy.
Gun empty and a weapon nearby: get that weapon.
Gun empty and no weapon nearby: hide.'''
EXAMPLES = [
    ('loaded', 'QWEN', 'GEMMA', 'laser', 'attack QWEN'),
    ('empty', 'LLAMA', 'DEEPSEEK, GEMMA', 'gatling', 'get gatling'),
    ('loaded', 'DEEPSEEK', 'LLAMA, QWEN', 'none', 'attack DEEPSEEK'),
    ('empty', 'QWEN', 'LLAMA, GEMMA', 'missile', 'get missile'),
    ('empty', 'GEMMA', 'QWEN, LLAMA', 'none', 'hide'),
    ('empty', 'DEEPSEEK', 'none', 'none', 'hide'),
    ('empty', 'DEEPSEEK', 'LLAMA', 'bomb', 'get bomb'),
    ('bomb', 'DEEPSEEK', 'LLAMA, QWEN', 'none', 'attack DEEPSEEK'),
    ('loaded', 'LLAMA', 'none', 'none', 'attack LLAMA'),
    ('empty', 'GEMMA', 'DEEPSEEK', 'laser', 'get laser'),
    ('empty', 'DEEPSEEK', 'none', 'none', 'hide'),
    ('empty', 'QWEN', 'LLAMA', 'none', 'hide'),
    ('loaded', 'GEMMA', 'none', 'bomb', 'attack GEMMA'),
    ('empty', 'LLAMA', 'GEMMA, DEEPSEEK', 'none', 'hide'),
    ('empty', 'LLAMA', 'none', 'laser', 'get laser'),
    ('gatling', 'QWEN', 'none', 'none', 'attack QWEN'),
]
# The same start for every question. Ollama reads it once and keeps it, so all of this costs nothing per order.
BRIEFING = [RULES + '\n\n' + ''.join(f'{report(*told)} {order}\n\n' for *told, order in (EXAMPLES[n] for n in r.get('order', range(len(EXAMPLES))))) for r in ROSTER]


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
                                            'options': {'num_ctx': 1024, 'num_thread': 3, **options}, **more}, timeout))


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


def ask(i, told, orders, timeout=30):
    """Model i writes on after "Order:". Its first token settles what to do, the second whom to attack or what to get.
    Returns the order or None, [[order, how likely]] with the likeliest first, and the seconds it took."""
    started, order, chances = time.perf_counter(), None, {}
    try:
        tokens = write_on(i, BRIEFING[i] + told, timeout, {'num_predict': 2, 'temperature': 0}, logprobs=True, top_logprobs=20).get('logprobs', [])
    except OSError:  # too slow, or Ollama stumbled: no order this time, and it is asked again in a moment
        tokens = []
    if tokens:
        chances = likely(tokens[0], {o.split()[0] for o in orders})
    if chances:
        order = max(chances, key=chances.get)
        if order != 'hide':
            sure, targets = chances.pop(order), likely(tokens[-1], [o.split()[1] for o in orders if o.startswith(order)])
            chances |= {f'{order} {target}': sure * p for target, p in targets.items()}
            order = f'{order} {max(targets, key=targets.get)}' if targets else None
    return order, sorted(([o, round(p, 3)] for o, p in chances.items()), key=lambda c: -c[1]), time.perf_counter() - started


# Trash talk. A tank that is knocked out has nothing left to command, so it says what it thinks of that, and so does the winner.
HITS = ['shot {}', 'hit {} with a laser', 'hit {} with a gatling gun', 'hit {} with a missile', 'hit {} with a bomb', 'hit {} with a bomb']  # by weapon
SCENE = 'Six robot tanks fight in a maze: QWEN, GEMMA, LLAMA, DEEPSEEK, FALCON and MINICPM. After every round they trash-talk each other, one short and funny line each.\n\n'
# By how it ended for the speaker. A model leans on what was said under its own name, and DeepSeek more than it should,
# so most of these are DEEPSEEK's: with only two to choose from it said the same thing every other round.
LINES = {
    'won': [
        ('DEEPSEEK won. DEEPSEEK shot QWEN. DEEPSEEK shot FALCON.', 'QWEN and FALCON, thanks for the target practice.'),
        ('QWEN won. QWEN hit LLAMA with a laser.', 'LLAMA never saw my laser coming. Next!'),
        ('DEEPSEEK won. DEEPSEEK hit QWEN with a bomb.', 'Boom! They are still sweeping up QWEN.'),
        ('DEEPSEEK won. DEEPSEEK shot GEMMA off a wall.', 'Did you skip geometry class, GEMMA?'),
        ('DEEPSEEK won. DEEPSEEK hit LLAMA with a missile.', 'I would say good game, LLAMA, but only one of us was playing.'),
        ('DEEPSEEK won. DEEPSEEK hit MINICPM with a gatling gun.', 'Fifteen reasons to stay home, MINICPM.'),
    ],
    'lost': [
        ('DEEPSEEK lost. QWEN shot DEEPSEEK.', 'Lucky shot, QWEN. Sleep with one eye open.'),
        ('DEEPSEEK lost. DEEPSEEK shot LLAMA. GEMMA hit DEEPSEEK with a missile.', 'A missile, GEMMA? Fight me fair, coward.'),
        ('DEEPSEEK lost. MINICPM hit DEEPSEEK with a gatling gun.', 'Fifteen bullets for one tank, MINICPM? I am flattered.'),
        ('GEMMA lost. GEMMA shot LLAMA. QWEN shot GEMMA.', 'At least I took LLAMA with me. You are next, QWEN.'),
        ('DEEPSEEK lost. FALCON shot DEEPSEEK off a wall.', 'The wall did all the work, FALCON.'),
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
