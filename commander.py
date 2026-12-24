"""The four commanders. Each is a small language model that gives its own tank orders; driver.npz carries them out."""
import json
import math
import re
import time
import urllib.request

from sim import ATTACK, GRAB, HIDE, HZ, ITEMS, TANKS, cell_of, shots

OLLAMA = 'http://127.0.0.1:11500'

# Any Ollama tag works here, and so does a Hugging Face GGUF: 'hf.co/<user>/<repo>:<quant>'.
ROSTER = [
    {'name': 'QWEN', 'model': 'qwen3:0.6b', 'label': 'Qwen3 0.6B'},
    {'name': 'GEMMA', 'model': 'gemma3:1b', 'label': 'Gemma 3 1B'},
    {'name': 'LLAMA', 'model': 'llama3.2:1b-instruct-q4_K_M', 'label': 'Llama 3.2 1B'},
    {'name': 'DEEPSEEK', 'model': 'deepseek-r1:1.5b', 'label': 'DeepSeek-R1 1.5B'},
]
WEAPONS = ['', 'laser', 'gatling', 'missile', 'bomb']  # in the order sim.py numbers them
NEARBY = 3  # steps to a weapon worth a detour, as long as no enemy is closer


def report(gun, closest, others, weapon):
    return f'Gun: {gun}\nClosest enemy: {closest}\nOther enemies: {others}\nWeapon nearby: {weapon}\nOrder:'


def look(a, i):
    """What commander i is told, and what each order it can give means to its driver."""
    tank, item, power, dist = a.tank[0], a.item[0], a.power[0], a.dist[0]
    here = cell_of(tank[i, 0], tank[i, 1])
    away = lambda thing: dist[here, cell_of(thing[0], thing[1])]
    foes = sorted((j for j in range(TANKS) if j != i and a.alive[0, j]), key=lambda j: away(tank[j]))
    crates = [] if power[i] else sorted((k for k in range(ITEMS) if item[k, 2]), key=lambda k: away(item[k]))
    names, kinds = [ROSTER[j]['name'] for j in foes], [WEAPONS[int(item[k, 2])] for k in crates]
    orders = {f'attack {name}': (ATTACK, j) for name, j in zip(names, foes)} | {'hide': (HIDE, 0)}
    for kind, k in zip(kinds, crates):
        orders.setdefault(f'get {kind}', (GRAB, k))  # the closest of its kind
    near = crates and away(item[crates[0]]) <= NEARBY and away(item[crates[0]]) < away(tank[foes[0]])
    gun = WEAPONS[power[i]] or ('empty' if shots(a.shell[0], a.own[0], a.kind[0], i)[0] > HZ else 'loaded')
    return report(gun, names[0], ', '.join(names[1:]) or 'none', kinds[0] if near else 'none'), orders


# Everything a commander knows about its job. The rules are the ones that won the most rounds when tried out with these drivers.
# Models this small follow examples far better than instructions, and a text to carry on far better than a chat.
RULES = '''You command a tank in a maze battle against three other tanks. Your driver steers, dodges and shoots. You choose what the driver goes for.
Weapon nearby: get that weapon.
No weapon nearby and the gun loaded, or a weapon in the gun: attack the closest enemy.
No weapon nearby and the gun empty: hide.'''
EXAMPLES = [
    ('loaded', 'LLAMA', 'QWEN, GEMMA', 'none', 'attack LLAMA'),
    ('empty', 'QWEN', 'DEEPSEEK', 'laser', 'get laser'),
    ('empty', 'GEMMA', 'LLAMA, QWEN', 'none', 'hide'),
    ('missile', 'DEEPSEEK', 'GEMMA', 'none', 'attack DEEPSEEK'),
    ('loaded', 'QWEN', 'LLAMA', 'bomb', 'get bomb'),
    ('loaded', 'GEMMA', 'none', 'none', 'attack GEMMA'),
    ('empty', 'DEEPSEEK', 'QWEN, LLAMA', 'gatling', 'get gatling'),
    ('empty', 'LLAMA', 'none', 'none', 'hide'),
    ('loaded', 'QWEN', 'GEMMA, DEEPSEEK', 'none', 'attack QWEN'),
    ('empty', 'GEMMA', 'none', 'missile', 'get missile'),
    ('empty', 'QWEN', 'DEEPSEEK, GEMMA', 'none', 'hide'),
    ('laser', 'LLAMA', 'DEEPSEEK, QWEN', 'none', 'attack LLAMA'),
    ('loaded', 'DEEPSEEK', 'LLAMA, GEMMA', 'laser', 'get laser'),
    ('loaded', 'DEEPSEEK', 'QWEN', 'none', 'attack DEEPSEEK'),
    ('empty', 'LLAMA', 'GEMMA', 'bomb', 'get bomb'),
    ('empty', 'DEEPSEEK', 'LLAMA', 'none', 'hide'),
]
# The same start for every question. Ollama reads it once and keeps it, so all of this costs nothing per order.
BRIEFING = RULES + '\n\n' + ''.join(f'{report(*told)} {order}\n\n' for *told, order in EXAMPLES)


def post(path, body, timeout=30):
    request = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {'content-type': 'application/json'})
    return urllib.request.urlopen(request, timeout=timeout)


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
        tokens = json.load(post('/api/generate', {
            'model': ROSTER[i]['model'], 'prompt': BRIEFING + told, 'raw': True, 'stream': False, 'logprobs': True, 'top_logprobs': 20,
            'options': {'num_predict': 2, 'temperature': 0, 'num_ctx': 1024, 'num_thread': 3},
        }, timeout)).get('logprobs', [])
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


# Between rounds a model has nothing to command, so it says what it thinks of the last one.
SPIRIT = 'You are {}, a proud robot tank in a maze battle. After each round you say one short line of trash talk, at most 10 words. Mention what just happened.'
LINES = [
    ('You won. You hit LLAMA with a laser.', 'LLAMA never saw my laser coming. Next!'),
    ('You lost. GEMMA shot you.', 'Lucky shot, GEMMA. Sleep with one eye open.'),
    ('You lost. You shot yourself.', 'That wall betrayed me. I demand a rematch.'),
    ('You won. You shot DEEPSEEK. You shot QWEN.', 'DEEPSEEK and QWEN, thanks for the target practice.'),
    ('You lost. You shot GEMMA. QWEN hit you with a missile.', 'A missile, QWEN? Fight me fair, coward.'),
]


def react(i, news):
    """One line from model i about its round. It may ramble or stop halfway, so only its first sentence counts, or two if that one is tiny."""
    messages = [{'role': 'system', 'content': SPIRIT.format(ROSTER[i]['name'])}]
    for told, said in LINES:
        messages += [{'role': 'user', 'content': told}, {'role': 'assistant', 'content': said}]
    reply = json.load(post('/api/chat', {
        'model': ROSTER[i]['model'], 'messages': messages + [{'role': 'user', 'content': news}], 'stream': False, 'think': False,
        'options': {'num_predict': 24, 'temperature': 0.9, 'num_ctx': 1024, 'num_thread': 3, 'stop': ['\n']},
    }))
    sentences = re.findall(r'[^.!?]+[.!?]+', re.sub(r'["“”*_#]', '', reply['message']['content']))
    return ''.join(sentences[:2 if sentences and len(sentences[0].strip()) < 18 else 1]).strip()
