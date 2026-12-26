"""Runs the match and streams it to the page: python server.py"""
import atexit
import base64
import contextlib
import ctypes
import glob
import json
import math
import os
import queue
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import commander
import tactics
from commander import OLLAMA, ROSTER
from sim import (AFTER, AT_DODGE, BOMB, CAN_FIRE, CELLS, DODGE, H, HOMING, HOMING_AFTER, HOMING_LIFE, HZ, KINDS, LASER, LASER_STEPS, MUZZLE, NONE, QUICK, ROUND, RUSH, SHARD,
                 SHELL_V, SPIN, STEP, TANKS, W, Arena, cell_of, charged, corners, futures, goal_cell, shots, steer, way)

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 4177
URL = f'http://localhost:{PORT}'
THINK_EVERY = 2.0  # seconds between orders; the rest of the CPU keeps the game smooth
READY = 1.5, 4.0  # seconds that the tanks stand in place when a round begins: at least, and at most, if first orders are still missing
BREAK = 7.0  # seconds between rounds, while the page replays the last kill in slow motion and the winner has its say

arena = Arena()
lock = threading.Lock()
turn = threading.Semaphore(1)  # one model thinks at a time, in the order they asked. All at once are far slower, every one of them.
viewers = set()
score = [{'wins': 0, 'kills': 0, 'own': 0, 'calls': 0, 'right': 0} for _ in ROSTER]  # right: how many of its calls were what its coach wants
minds = [None] * TANKS
known = [tactics.known()[r['name']] for r in ROSTER]  # the tactics of each commander, and the examples it learned them by
briefings = [commander.brief(k['rules'], k['examples']) for k in known]
awake = []  # the models that are loaded and in command
wheel = {}  # for every open page: None, or [the tank its person drives, the keys they hold, the keys they pressed since the last tick]
# The round on the page, the one the commanders think about, which is already the next during the break, whether the score starts over with the next one,
# and what a page needs that is opened just now.
state = {'round': 0, 'plan': 0, 'live': False, 'reset': False, 'setup': '', 'frame': None, 'walls': {'v': arena.v[0].tolist(), 'h': arena.h[0].tolist()}}


# ---- streaming to the page

def send(kind, **data):
    line = f'data: {json.dumps({"type": kind, **data}, separators=(",", ":"))}\n\n'.encode()
    for q in list(viewers):
        try:
            q.put_nowait(line)
        except queue.Full:
            viewers.discard(q)


def setup(text):
    state['setup'] = text
    print(text, flush=True)
    send('setup', text=text)


def scene():
    return {'round': state['round'], 'minds': minds if state['plan'] == state['round'] else [None] * TANKS, 'score': score, **state['walls']}


class Page(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    files = {'/': ('index.html', 'text/html; charset=utf-8'), '/display.woff2': ('display.woff2', 'font/woff2'), '/text.woff2': ('text.woff2', 'font/woff2')}

    def log_message(self, *_):
        pass

    def handle(self):
        with contextlib.suppress(ConnectionError):  # a browser that is closed may just hang up
            super().handle()

    def do_GET(self):
        if self.path == '/events':
            return self.stream()
        name, kind = self.files.get(self.path, (None, 'text/plain'))
        body = open(os.path.join(HERE, 'docs', name), 'rb').read() if name else b'Not found'
        self.send_response(200 if name else 404)
        for k, v in (('content-type', kind), ('content-length', len(body)), ('cache-control', 'no-cache')):
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        size = self.headers.get('content-length', '')
        ok = ours(self.headers.get('host', ''), self.headers.get('origin')) and size.isdecimal() and int(size) < 200
        if ok:
            body = self.rfile.read(int(size))
            ok = drive(body) if self.path == '/drive' else change_driver(self.path)
        self.send_response(204 if ok else 400)
        if not ok:
            self.send_header('connection', 'close')  # its body may still be waiting to be read
        self.end_headers()

    def stream(self):
        self.close_connection = True  # when this ends, or a page that was dropped would wait for more instead of asking again
        self.send_response(200)
        self.send_header('content-type', 'text/event-stream')
        self.send_header('cache-control', 'no-store')
        self.end_headers()
        q = queue.Queue(HZ * 5)
        with lock:
            hello = {'type': 'hello', 'roster': [r | {'rules': k['rules'], 'league': k.get('league')} for r, k in zip(ROSTER, known)], 'setup': state['setup'], 'w': W, 'height': H, 'hz': HZ,
                     'brain': driver.brain, 'stages': [d.brain['moves'] for d in stages], 'page': id(q), 'frame': state['frame'], **scene()}
            viewers.add(q)
            wheel[id(q)] = None
        try:
            self.wfile.write(f'data: {json.dumps(hello)}\n\n'.encode())
            while q in viewers:
                try:
                    self.wfile.write(q.get(timeout=5))
                except queue.Empty:
                    self.wfile.write(b': still here\n\n')
        except OSError:
            pass
        viewers.discard(q)
        with lock:
            del wheel[id(q)]  # its tank goes back to the network


def ours(host, origin):
    """Any website open in this browser can post to this port, so only our own page is listened to. With Docker in between, its port may be another one than PORT."""
    return host.split(':')[0] in ('localhost', '127.0.0.1') and origin == f'http://{host}'


def drive(body):
    """A person takes a tank, presses other keys or gives it back: {"page": from hello, "tank": 0 to 3 or null, "keys": [go, turn, fire] as in sim.tick()}"""
    try:
        m = json.loads(body)
        tank = None if m['tank'] is None else range(TANKS).index(m['tank'])  # index() finds nothing but the numbers that are allowed
        keys = [range(n).index(k) for n, k in zip((3, 3, 2), m['keys'], strict=True)]
        with lock:
            _, held, pressed = wheel.pop(m['page']) or (None, [0, 0, 0], [0, 0, 0])
            # A key that is up again before the next tick still counts for that one. Space fires once however long it is held:
            # tick() takes a held key for a second press, and that bursts a bomb right in front of its own tank.
            fire = state['live'] and keys[2] > held[2] or pressed[2]
            wheel[m['page']] = None if tank is None else [tank, keys, [keys[0] or pressed[0], keys[1] or pressed[1], int(fire)]]
    except (ValueError, TypeError, KeyError):
        return False
    return True


# ---- Ollama

def start_ollama():
    """A private Ollama on its own port: the desktop app's default keeps only 3 models loaded, and we need all of them."""
    def up():
        try:
            version = json.load(urllib.request.urlopen(OLLAMA + '/api/version', timeout=2))['version']
        except OSError:
            return False
        if (0, 0, 0) < tuple(map(int, re.findall(r'\d+', version)[:3])) < (0, 12, 11):  # an older one does not tell the odds of an answer. One that somebody built at home is a 0.0.0
            raise RuntimeError(f'Ollama {version} is too old for this game. Get the newest one free from ollama.com and start the game again')
        return True
    if up():
        return
    installed = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Programs', 'Ollama', 'ollama.exe')
    exe = installed if os.path.exists(installed) else shutil.which('ollama')
    if not exe:
        raise RuntimeError('Ollama is not installed. Get it free from ollama.com')
    process = subprocess.Popen([exe, 'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={
        **os.environ, 'OLLAMA_HOST': OLLAMA.split('//')[1], 'OLLAMA_MAX_LOADED_MODELS': str(len(ROSTER)), 'OLLAMA_NUM_PARALLEL': '1', 'OLLAMA_KEEP_ALIVE': '30m',
        'OLLAMA_NOPRUNE': '1',  # or it throws away every download that is not finished, its own and those of the desktop app
        'LLAMA_ARG_SWA_FULL': '1',  # without it Gemma re-reads its whole prompt every time, 10 times slower
    })
    tie(process)
    for _ in range(60):
        if up():
            return
        time.sleep(0.5)
    raise RuntimeError('Ollama did not start')


def tie(process):
    """Ends Ollama together with this program, however that ends: its model processes hold gigabytes and outlive a plain kill.
    Also keeps those processes below normal priority. Left alone they raise themselves above the game and the browser."""
    if sys.platform != 'win32':
        atexit.register(process.terminate)
        return
    kernel, limits = ctypes.windll.kernel32, bytearray(144)  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, with only these set:
    struct.pack_into('<I', limits, 16, 0x2000 | 0x20)  # KILL_ON_JOB_CLOSE, which also works when our window is just shut, and PRIORITY_CLASS:
    struct.pack_into('<I', limits, 56, 0x4000)  # below normal
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
    kernel.SetInformationJobObject(job, 9, (ctypes.c_char * 144).from_buffer(limits), 144)
    kernel.AssignProcessToJobObject(job, ctypes.c_void_p(int(process._handle)))


def pull(model, label):
    have = [m['name'] for m in json.load(urllib.request.urlopen(OLLAMA + '/api/tags', timeout=30))['models']]
    if model in have:
        return
    shown = -1
    for line in commander.post('/api/pull', {'model': model}, timeout=600):
        p = json.loads(line)
        if p.get('error'):
            raise OSError(p['error'])
        pct = 100 * p.get('completed', 0) // p['total'] if p.get('total') else 0
        if pct != shown:
            shown = pct
            setup(f'Downloading {label}: {pct}%')


# ---- the two halves of a player

def nearest_enemy(i):
    others = [j for j in range(TANKS) if j != i and arena.alive[0, j]]
    return min(others, key=lambda j: way(arena.dist[0], *arena.tank[0, i, :2], *arena.tank[0, j, :2]), default=None)


def valid(i):
    return goal_cell(arena.dist[0], arena.tank[0], arena.alive[0], arena.goal[0], i) >= 0


def ready(i):
    return (state['live'] or state['plan'] > state['round']) and viewers and arena.alive[0, i] and arena.alive[0].sum() > 1


def command(i):
    """Commander thread: look, ask the model, pass its order to the driver, repeat."""
    while True:
        if not ready(i):
            time.sleep(0.05)
            continue
        with turn:
            with lock:
                if not ready(i):  # any more, after waiting for its turn
                    continue
                this_round = state['plan']
                told, counts, means = commander.look(arena, i, known[i]['rules'])
            started = time.perf_counter()
            chances, took = commander.ask(i, briefings[i], told, known[i]['weights'])
        with lock:
            if state['plan'] == this_round and arena.alive[0, i]:
                rule = chances.index(max(chances)) if chances else None
                if chances:
                    arena.goal[0, i] = means[rule][0]
                right = bool(chances) and means[rule][0] == means[counts][0]  # another rule with the same order is fine
                score[i]['calls'] += 1
                score[i]['right'] += right
                minds[i] = {'rule': rule, 'counts': counts, 'right': right, 'order': means[rule][1] if chances else None, 'chances': [round(p, 3) for p in chances], 'ms': round(took * 1000), 'asked': told}
                if state['live']:  # or else it comes with the round
                    send('mind', i=i, mind=minds[i])
        while state['plan'] == this_round and (not state['live'] or time.perf_counter() - started < THINK_EVERY and valid(i)):
            time.sleep(0.05)


def react(i, won, hits):
    """Passes on what model i has to say about its round, unless the next one has begun by then."""
    this_round, said = state['round'], None
    for _ in range(3):
        try:
            with turn:
                if state['round'] != this_round:
                    return
                said = commander.react(i, won, hits)
        except OSError:
            return
        if said:
            break
        time.sleep(0.05)  # the tanks that are still in the game give their orders before the next try
    with lock:
        if said and state['round'] == this_round:
            send('line', i=i, text=said)


def wake():
    """Gets the models ready while the match is already on, one at a time. Until a commander is awake its driver goes for the nearest enemy."""
    missing = []
    try:
        setup('Starting Ollama')
        start_ollama()
        for i, r in enumerate(ROSTER):
            try:
                pull(r['model'], r['label'])
                setup(f"Waking {r['label']}")
                commander.write_on(i, briefings[i], timeout=300, options={'num_predict': 1})  # loads it and has it read its briefing
            except OSError as error:  # no internet, or too little memory: the others can still play
                print(f"{r['label']}: {error}", flush=True)
                missing.append(r['label'])
                why = str(error).rsplit(': ', 1)[-1]
                continue
            awake.append(i)
            threading.Thread(target=command, args=(i,), daemon=True).start()
        state['reset'] = True
        setup(f"{', '.join(missing)} can't join: {why}. Start the game again for another try" if missing else '')
        for how in ('lost', 'won'):  # they need this for their first lines, and to read it then would hold up everybody's orders for the next round
            for i in awake:
                time.sleep(1)  # the others want their turn as well
                with contextlib.suppress(OSError), turn:
                    commander.write_on(i, commander.scene(how), options={'num_predict': 1})
    except Exception as error:
        setup(str(error))


class Driver:
    """The network trained by train.py, in plain numpy."""

    def __init__(self, file):
        w = np.load(file)
        self.layers = [(w[f'pi.{n}.weight'].T.astype(np.float32), w[f'pi.{n}.bias'].astype(np.float32)) for n in (0, 2, 4)]
        # The page draws the strongest signals running through the network, so it needs the weights too. One byte each will do.
        self.brain = {'sizes': [len(self.layers[0][0])] + [len(b) for _, b in self.layers], 'moves': int(w['moves']) if 'moves' in w else 0,
                      'weights': [base64.b64encode((m / abs(m).max() * 127).round().astype(np.int8).tobytes()).decode() for m, _ in self.layers]}

    def __call__(self, obs):
        x, self.seen = obs, [obs]
        for n, (weight, bias) in enumerate(self.layers):
            x = x @ weight + bias
            if n < 2:
                x = np.tanh(x)
                self.seen.append(x)
        x[obs[:, CAN_FIRE] == 0, 9] = -1e9
        heads = x[:, :3], x[:, 3:8], x[:, 8:]
        for part in heads:
            p = np.exp(part - part.max(1, keepdims=True))
            self.seen.append(p / p.sum(1, keepdims=True))
        # Nearly always its first choice: that is calmer and wins more than the dice it rolls in training to find new tricks.
        # Without any chance at all, two tanks can wait for each other around a corner until time is up.
        return np.stack([(part + 0.3 * np.random.gumbel(size=part.shape)).argmax(1) for part in heads], 1).astype(np.int64)

    def scan(self, i):
        """Everything tank i's network sees, thinks and wants, one printable character per number."""
        return (35.5 + 45 * (1 + np.concatenate([layer[i] for layer in self.seen]).clip(-1, 1))).astype(np.uint8).tobytes().decode()


driver = Driver(os.path.join(HERE, 'driver.npz'))
# What the page can put into all four tanks, least practised first. The files in the repository are the early days of a second driver, which started from zero and
# stopped at 10 million moves. They are not the past of driver.npz: that one grew up with fewer senses, so its early days cannot drive here.
stages = sorted(map(Driver, glob.glob(os.path.join(HERE, 'drivers', '*.npz'))), key=lambda d: d.brain['moves']) + [driver]


def change_driver(path):
    """Puts the driver with that much practice into all four tanks: /driver/<moves>"""
    global driver
    for stage in stages:
        if path == f"/driver/{stage.brain['moves']}":
            with lock:
                driver = stage
                send('driver', brain=stage.brain)
            return True


line, line9 = np.empty((12, 2)), np.empty((9, DODGE // 2 + 1, 2))


def ahead(x, y, vx, vy, steps):
    return np.round(line[:corners(arena.v[0], arena.h[0], x, y, vx, vy, steps, line)], 3).tolist()


def ahead_of_gun(i, steps):
    x, y, a = arena.tank[0, i]
    c, s = math.cos(a), math.sin(a)
    return ahead(x + c * MUZZLE, y + s * MUZZLE, c * SHELL_V, s * SHELL_V, steps)


def xray(i):
    """What the page shows of tank i in X-ray mode: [order, its target, the road there, where a shot would go now, the network,
    and while a shell is coming the nine ways out it is weighing, each cut off where it would be hit]"""
    goal, road = goal_cell(arena.dist[0], arena.tank[0], arena.alive[0], arena.goal[0], i), [cell_of(*arena.tank[0, i, :2])]
    while goal >= 0 and road[-1] != goal and len(road) < CELLS:
        road.append(int(arena.nxt[0, road[-1], goal]))
    loaded = arena.power[0, i] or shots(arena.gun[0], arena.shell[0], arena.own[0], arena.kind[0], i)[0] == 0
    ways, until = None, driver.seen[0][i, AT_DODGE:AT_DODGE + 9]
    if until.min() < 1:
        futures(arena.v[0], arena.h[0], arena.tank[0], i, int(arena.burst[0, i]) if arena.power[0, i] == LASER else 0, line9)
        ways = [np.round(w[:len(w) if t == 1 else int(t * DODGE) // 2 + 2], 2).tolist() for w, t in zip(line9, until)]
    return [*arena.goal[0, i].tolist(), road, ahead_of_gun(i, 75) if loaded else None, driver.scan(i), ways]


def shell_line(n):
    """[slot, x, y, owner, kind, whom a missile is after, the way it will fly]"""
    x, y, vx, vy, life, _ = arena.shell[0, n].tolist()
    kind, after = int(arena.kind[0, n]), -1
    if kind == HOMING and life < HOMING_LIFE - HOMING_AFTER:
        after = int(steer(arena.nxt[0], arena.dist[0], arena.tank[0], arena.alive[0], x, y, vx, vy)[2])
    return [n, round(x, 3), round(y, 3), int(arena.own[0, n]), kind, after] + ([ahead(x, y, vx, vy, HZ)] if kind in (NONE, BOMB) else [])


def lay_out():
    """The next round, for the commanders to study while the page still replays the last one."""
    with lock:
        arena.reset(field=state['plan'] % 3)  # open, a few walls, a maze
        minds[:] = [None] * TANKS
        for i in range(TANKS):
            arena.goal[0, i] = RUSH, nearest_enemy(i)
        state['plan'] += 1


def play_round():
    with lock:
        if state['reset']:  # everybody who can is in command now. Before, it was the same driver with the same order against itself
            state['reset'] = False
            for s in score:
                s.update(dict.fromkeys(s, 0))
        state.update(round=state['plan'], live=True, frame=None, walls={'v': arena.v[0].tolist(), 'h': arena.h[0].tolist()})
        send('round', **scene())
    ending, hits, clock = None, [], time.perf_counter()
    while True:
        if not viewers:  # nobody watching means nobody playing: it would only heat the laptop
            time.sleep(0.1)
            clock = time.perf_counter()
            continue
        with lock:
            if arena.clock[0, 0] % STEP == 0:
                for i in range(TANKS):
                    # A dead target voids the order. The driver goes for the closest enemy until the next one.
                    if arena.alive[0, i] and not valid(i) and nearest_enemy(i) is not None:
                        arena.goal[0, i] = RUSH, nearest_enemy(i)
                wish = driver(arena.observe())
            keys, driven = wish.copy(), [seat for seat in wheel.values() if seat]
            for seat in driven:  # a person takes the place of the network, and may change keys on any tick
                tank, held, pressed = seat
                keys[tank], seat[2] = [held[0] or pressed[0], held[1] or pressed[1], pressed[2]], [0, 0, 0]
            shell, own, kind, alive = arena.shell[0], arena.own[0], arena.kind[0], arena.alive[0]
            was = {n: (int(own[n]), int(kind[n]), *np.round(shell[n, :4], 3).tolist()) for n in np.flatnonzero(shell[:, 4] > 0).tolist()}
            killer, got, beams = arena.tick(keys)
            now = np.flatnonzero(shell[:, 4] > 0).tolist()
            events = [['fire', int(own[n]), *np.round(shell[n, :2], 3).tolist(), int(kind[n])] for n in now if n not in was and kind[n] != SHARD]
            events += [['burst', i, x, y] for n, (i, k, x, y, _, _) in was.items() if k == BOMB and (n not in now or kind[n] != BOMB)]
            events += [['bounce', i, x, y] for n, (i, k, x, y, vx, vy) in was.items() if k in (NONE, BOMB) and (shell[n, 2] * vx < 0 or shell[n, 3] * vy < 0)]
            events += [['laser', i, np.round(b, 3).tolist()] for i, b in enumerate(beams) if b is not None]
            events += [['got', i, int(got[i])] for i in range(TANKS) if got[i]]
            for i in range(TANKS):
                if killer[i] >= 0:
                    k = int(killer[i]) % TANKS
                    score[k]['own' if k == i else 'kills'] += 1
                    hits.append((i, k, int(killer[i]) // TANKS % KINDS, int(killer[i]) // TANKS // KINDS))  # victim, killer, weapon, bounces
                    events.append(['kill', *hits[-1]])
                    if i in awake:
                        threading.Thread(target=react, args=(i, False, hits[:]), daemon=True).start()
            t = arena.tank[0]
            frame = {
                't': int(arena.clock[0, 0]),
                'k': [[round(t[i, 0], 3), round(t[i, 1], 3), round(t[i, 2], 3), int(arena.power[0, i]) or (2 if arena.burst[0, i] else 0),
                       round(int(arena.gun[0, i, 0]) / QUICK, 3), *keys[i].tolist()] if alive[i] else None for i in range(TANKS)],
                's': [shell_line(n) for n in now],
                'w': [[int(arena.gun[0, i, 1]), round(charged(arena.power[0], arena.burst[0], arena.gun[0], i), 2)] for i in range(TANKS)],  # its own weapon, and how far it is charged
                # where a loaded laser points, and once it is fired the whole line that it will burn, and how soon
                'l': [[i, ahead_of_gun(i, LASER_STEPS if arena.burst[0, i] else 53), round(int(arena.burst[0, i]) / SPIN, 2)] for i in range(TANKS) if alive[i] and arena.power[0, i] == LASER],
                'n': {tank: wish[tank].tolist() for tank, *_ in driven},  # what the network would do where a person drives
            }
            if events:
                frame['e'] = events
            if frame['t'] % STEP == 1:
                frame['x'] = [xray(i) if alive[i] else None for i in range(TANKS)]
            left = int(alive.sum())
            state['frame'] = {**(state['frame'] or {}), **frame, 'e': []}  # with the last X-ray, which not every frame has
        send('frame', **frame)
        if frame['t'] == 1:
            while (waited := time.perf_counter() - clock) < READY[0] or waited < READY[1] and any(minds[i] is None for i in awake):
                time.sleep(0.05)
            clock = time.perf_counter()
            with lock:
                for seat in filter(None, wheel.values()):
                    seat[2] = [0, 0, 0]  # a key that was tapped during the wait is forgotten, or Space would fire at the start
        # Like AZ, play on for a moment: the last tank can still be caught by a shell in the air.
        if ending is None and (left <= 1 or arena.clock[0, 0] >= ROUND):
            ending = arena.clock[0, 0] + AFTER
        if ending is not None and (arena.clock[0, 0] >= ending or left == 0):
            break
        clock += 1 / HZ
        time.sleep(max(0, clock - time.perf_counter()))
        if time.perf_counter() - clock > 0.5:
            clock = time.perf_counter()
    state['live'] = False
    alive = np.flatnonzero(arena.alive[0])
    winner = int(alive[0]) if len(alive) == 1 else None
    if winner is not None:
        score[winner]['wins'] += 1
    send('over', winner=winner, score=score)
    if winner in awake:
        threading.Thread(target=react, args=(winner, True, hits), daemon=True).start()
    lay_out()
    time.sleep(BREAK)


def open_page():
    """A window of its own, without tabs or an address bar, when Chrome or Edge is there to give one."""
    for home in ('PROGRAMFILES', 'PROGRAMFILES(X86)', 'LOCALAPPDATA'):
        for app in (r'Google\Chrome\Application\chrome.exe', r'Microsoft\Edge\Application\msedge.exe'):
            path = os.path.join(os.environ.get(home, ''), app)
            if os.path.exists(path):
                return subprocess.Popen([path, f'--app={URL}', '--start-maximized'])
    webbrowser.open(URL)


def warm_up():
    """Compiles the physics before anybody is watching. The Dockerfile does it too, so nobody has to wait for it there."""
    driver(arena.observe())
    arena.tick(np.zeros((TANKS, 3), np.int64))
    futures(arena.v[0], arena.h[0], arena.tank[0], 0, 0, line9)
    ahead_of_gun(0, HZ)
    commander.look(arena, 0, known[0]['rules'])


def main():
    for end in (signal.SIGTERM, getattr(signal, 'SIGHUP', signal.SIGTERM)):  # "docker stop", and a terminal that is closed. Windows has no SIGHUP
        signal.signal(end, signal.default_int_handler)  # the same as Ctrl+C. Without it the models would stay in memory
    ThreadingHTTPServer.allow_reuse_address = sys.platform != 'win32'  # Windows would let two copies share the port
    try:
        server = ThreadingHTTPServer((os.environ.get('TANKS_HOST', '127.0.0.1'), PORT), Page)
    except OSError:  # started twice: just show the one that is running
        return open_page()
    server.daemon_threads = True
    print('Getting the arena ready. The very first start takes about half a minute.', flush=True)
    warm_up()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=wake, daemon=True).start()
    print(f'Turing Tanks: {URL}. Close this window to stop.', flush=True)
    open_page()
    lay_out()
    try:
        while True:
            play_round()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
