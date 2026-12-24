"""The four commanders. Each is a small language model that gives its own tank orders; driver.npz carries them out."""
import json
import math
import random
import re
import time
import urllib.request

from sim import ATTACK, GRAB, HIDE, HZ, ITEMS, TANKS, cell_of, sees, shots

OLLAMA = 'http://127.0.0.1:11500'

# Any Ollama tag works here, and so does a Hugging Face GGUF: 'hf.co/<user>/<repo>:<quant>'.
ROSTER = [
    {'name': 'QWEN', 'model': 'qwen3:0.6b', 'label': 'Qwen3 0.6B'},
    {'name': 'GEMMA', 'model': 'gemma3:1b', 'label': 'Gemma 3 1B'},
    {'name': 'LLAMA', 'model': 'llama3.2:1b-instruct-q4_K_M', 'label': 'Llama 3.2 1B'},
    {'name': 'DEEPSEEK', 'model': 'deepseek-r1:1.5b', 'label': 'DeepSeek-R1 1.5B'},
]
WEAPONS = ['', 'laser', 'gatling', 'missile', 'bomb']  # in the order sim.py numbers them


def look(a, i):
    """What commander i is told, and the orders it can give. `key` is the word it answers with."""
    tank, alive, power, dist = a.tank[0], a.alive[0], a.power[0], a.dist[0]
    here = cell_of(tank[i, 0], tank[i, 1])
    away = lambda x, y: int(dist[here, cell_of(x, y)])
    empty = [shots(a.shell[0], a.own[0], a.kind[0], j)[0] > HZ and not power[j] for j in range(TANKS)]
    options = []
    for j in range(TANKS):
        if j != i and alive[j]:
            seen = sees(a.v[0], a.h[0], tank[i, 0], tank[i, 1], tank[j, 0], tank[j, 1])
            note = f'{away(tank[j, 0], tank[j, 1])} steps' + (', in sight' if seen else '') + (f', has {WEAPONS[power[j]]}' if power[j] else ', gun empty' if empty[j] else '')
            options.append({'key': ROSTER[j]['name'], 'name': f"attack {ROSTER[j]['name']}", 'note': note, 'goal': (ATTACK, j)})
    crates = {}
    if not power[i]:
        for k in sorted(range(ITEMS), key=lambda k: -away(a.item[0, k, 0], a.item[0, k, 1])):
            if a.item[0, k, 2]:
                crates[int(a.item[0, k, 2])] = k  # the nearest of each kind wins
    for kind, k in crates.items():
        options.append({'key': WEAPONS[kind], 'name': f'get the {WEAPONS[kind]}', 'note': f'{away(a.item[0, k, 0], a.item[0, k, 1])} steps', 'goal': (GRAB, k)})
    options.append({'key': 'hide', 'name': 'hide', 'note': 'stay away from everyone', 'goal': (HIDE, 0)})
    random.shuffle(options)  # so the order never hints at the answer
    return f'You have a {WEAPONS[power[i]]}.' if power[i] else 'Your gun is empty.' if empty[i] else 'Your gun is loaded.', options


def describe(me, options):
    pick = lambda goals: '\n'.join(f'{key} ({note})' for key, note, goal in options if goal in goals) or 'none'
    return f'{me}\nEnemies:\n{pick([ATTACK])}\nWeapons:\n{pick([GRAB])}\nOr: hide\nYour order?'


def example(me, enemies, weapons, answer):
    options = [(k, n, ATTACK) for k, n in enemies] + [(k, n, GRAB) for k, n in weapons]
    return [{'role': 'user', 'content': describe(me, options)}, {'role': 'assistant', 'content': answer}]


# The fixed start of every prompt. Ollama reads it once and reuses it, so the examples cost nothing per order.
BRIEFING = [{'role': 'system', 'content': '''You command a tank in a maze battle against three other tanks. Your driver steers, dodges and shoots. You choose what the driver goes for. Answer with one name only.
1. If your gun is loaded or you have a weapon, attack the enemy with the fewest steps.
2. If your gun is empty and a weapon is closer than every enemy, get that weapon.
3. If your gun is empty and an enemy is closer, hide.'''}]
for turn in [
    ('Your gun is loaded.', [('GEMMA', '6 steps'), ('LLAMA', '2 steps, in sight'), ('QWEN', '9 steps')], [('laser', '1 steps')], 'LLAMA'),
    ('Your gun is empty.', [('DEEPSEEK', '7 steps'), ('QWEN', '5 steps')], [('gatling', '2 steps'), ('missile', '6 steps')], 'gatling'),
    ('You have a laser.', [('QWEN', '3 steps, gun empty'), ('DEEPSEEK', '8 steps, has missile')], [], 'QWEN'),
    ('Your gun is empty.', [('LLAMA', '1 steps, in sight'), ('GEMMA', '4 steps')], [('laser', '7 steps')], 'hide'),
    ('Your gun is loaded.', [('LLAMA', '8 steps'), ('DEEPSEEK', '4 steps'), ('GEMMA', '6 steps, gun empty')], [('missile', '2 steps')], 'DEEPSEEK'),
    ('You have a bomb.', [('LLAMA', '9 steps'), ('GEMMA', '2 steps')], [], 'GEMMA'),
    ('Your gun is empty.', [('QWEN', '3 steps, has laser'), ('DEEPSEEK', '7 steps, in sight')], [], 'hide'),
    ('Your gun is empty.', [('GEMMA', '9 steps'), ('QWEN', '6 steps')], [('bomb', '3 steps')], 'bomb'),
]:
    BRIEFING += example(*turn)


def post(path, body, timeout=30):
    request = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {'content-type': 'application/json'})
    return urllib.request.urlopen(request, timeout=timeout)


def ask(i, me, options, timeout=30):
    """One word from model i, read as how likely it finds each order. Fills in o['p'] and returns the pick or None, the seconds it took, and the question."""
    started = time.perf_counter()
    content = describe(me, [(o['key'], o['note'], o['goal'][0]) for o in options])
    try:
        reply = json.load(post('/api/chat', {
            'model': ROSTER[i]['model'], 'messages': BRIEFING + [{'role': 'user', 'content': content}], 'stream': False, 'think': False,
            'logprobs': True, 'top_logprobs': 20, 'options': {'num_predict': 1, 'temperature': 0, 'num_ctx': 1024, 'num_thread': 3},
        }, timeout))
    except OSError:  # too slow, or Ollama stumbled: no order this time, and it is asked again in a moment
        reply = {}
    for o in options:
        o['p'] = 0.0
    for t in (reply.get('logprobs') or [{}])[0].get('top_logprobs', []):
        # One token is often only the start of a name ("GEM"), which is enough when it fits a single order. Capitals tell GEMMA from gatling.
        start = t['token'].strip()
        fits = [o for o in options if start and o['key'].startswith(start)] or [o for o in options if start and o['key'].lower().startswith(start.lower())]
        if len(fits) == 1:
            fits[0]['p'] += math.exp(t['logprob'])
    total = sum(o['p'] for o in options)
    for o in options:
        o['p'] = o['p'] / total if total else 0.0
    return (max(options, key=lambda o: o['p']) if total else None), time.perf_counter() - started, content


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
