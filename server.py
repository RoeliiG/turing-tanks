"""Runs the match and streams it to the page: python server.py"""
import atexit
import ctypes
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import commander
from commander import OLLAMA, ROSTER, WEAPONS
from sim import (AFTER, ATTACK, BOMB, CAN_FIRE, CELLS, H, HOMING, HOMING_AFTER, HOMING_LIFE, HZ, LASER, MUZZLE, NONE, ROUND, SHARD, SHELL_LIFE,
                 SHELL_V, STEP, TANKS, W, Arena, cell_of, corners, goal_cell, shots, steer)

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 4177
THINK_EVERY = 2.0  # seconds between orders; the rest of the CPU keeps the game smooth

arena = Arena()
lock = threading.Lock()
viewers = set()
score = [{'wins': 0, 'kills': 0, 'own': 0} for _ in ROSTER]
minds = [None] * TANKS
state = {'round': 0, 'live': False, 'setup': ''}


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
    return {'round': state['round'], 'v': arena.v[0].tolist(), 'h': arena.h[0].tolist(), 'score': score}


class Page(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    files = {'/': ('index.html', 'text/html; charset=utf-8'), '/display.woff2': ('display.woff2', 'font/woff2'), '/text.woff2': ('text.woff2', 'font/woff2')}

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path == '/events':
            return self.stream()
        name, kind = self.files.get(self.path, (None, 'text/plain'))
        body = open(os.path.join(HERE, 'public', name), 'rb').read() if name else b'Not found'
        self.send_response(200 if name else 404)
        for k, v in (('content-type', kind), ('content-length', len(body)), ('cache-control', 'no-cache')):
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def stream(self):
        self.send_response(200)
        self.send_header('content-type', 'text/event-stream')
        self.send_header('cache-control', 'no-store')
        self.end_headers()
        q = queue.Queue(HZ * 5)
        with lock:
            hello = {'type': 'hello', 'roster': ROSTER, 'setup': state['setup'], 'minds': minds, 'w': W, 'height': H, 'hz': HZ, **scene()}
            viewers.add(q)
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


# ---- Ollama

def start_ollama():
    """A private Ollama on its own port: the desktop app's default keeps only 3 models loaded, and we need 4."""
    def up():
        try:
            return urllib.request.urlopen(OLLAMA + '/api/version', timeout=2).status == 200
        except OSError:
            return False
    if up():
        return
    installed = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Programs', 'Ollama', 'ollama.exe')
    exe = installed if os.path.exists(installed) else shutil.which('ollama')
    if not exe:
        raise RuntimeError('Ollama is not installed. Get it free from ollama.com')
    process = subprocess.Popen([exe, 'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={
        **os.environ, 'OLLAMA_HOST': OLLAMA.split('//')[1], 'OLLAMA_MAX_LOADED_MODELS': '4', 'OLLAMA_NUM_PARALLEL': '1', 'OLLAMA_KEEP_ALIVE': '30m',
        'LLAMA_ARG_SWA_FULL': '1',  # without it Gemma re-reads its whole prompt every time, 10 times slower
    }, creationflags=getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))  # the models get what the game and the browser leave over
    atexit.register(stop, process)
    for _ in range(60):
        if up():
            return
        time.sleep(0.5)
    raise RuntimeError('Ollama did not start')


def stop(process):
    if sys.platform == 'win32':  # its model processes would outlive a plain kill
        subprocess.run(['taskkill', '/pid', str(process.pid), '/t', '/f'], capture_output=True)
    else:
        process.terminate()


def pull_models():
    have = [m['name'] for m in json.load(urllib.request.urlopen(OLLAMA + '/api/tags', timeout=30))['models']]
    for r in ROSTER:
        if r['model'] in have:
            continue
        shown = -1
        for line in commander.post('/api/pull', {'model': r['model']}, timeout=600):
            p = json.loads(line)
            if p.get('error'):
                raise RuntimeError(f"Could not download {r['label']}: {p['error']}")
            pct = 100 * p.get('completed', 0) // p['total'] if p.get('total') else 0
            if pct != shown:
                shown = pct
                setup(f"Downloading {r['label']}: {pct}%")


# ---- the two halves of a player

def nearest_enemy(i):
    here = cell_of(*arena.tank[0, i, :2])
    others = [j for j in range(TANKS) if j != i and arena.alive[0, j]]
    return min(others, key=lambda j: arena.dist[0, here, cell_of(*arena.tank[0, j, :2])], default=None)


def valid(i):
    return goal_cell(arena.dist[0], arena.tank[0], arena.alive[0], arena.power[0], arena.item[0], arena.goal[0], i) >= 0


def command(i):
    """Commander thread: look, ask the model, pass its order to the driver, repeat."""
    while True:
        with lock:
            ready = state['live'] and viewers and arena.alive[0, i] and arena.alive[0].sum() > 1
            if ready:
                this_round = state['round']
                me, options = commander.look(arena, i)
        if not ready:
            time.sleep(0.05)
            continue
        started = time.perf_counter()
        order, took, asked = commander.ask(i, me, options)
        with lock:
            if state['round'] == this_round and arena.alive[0, i]:
                if order:
                    arena.goal[0, i] = order['goal']
                minds[i] = {'order': order and order['name'], 'ms': round(took * 1000), 'asked': asked,
                            'options': [[o['name'], round(o['p'], 3)] for o in sorted(options, key=lambda o: -o['p'])[:3]]}
                send('mind', i=i, mind=minds[i])
        while time.perf_counter() - started < THINK_EVERY and valid(i) and state['round'] == this_round:
            time.sleep(0.05)


def wake():
    """Gets the models ready while the match is already on. Until a commander is awake its driver goes for the nearest enemy."""
    try:
        setup('Starting Ollama')
        start_ollama()
        pull_models()
        setup('Waking the four models')
        for i in range(TANKS):  # one at a time: the first answer includes loading the model and reading its briefing
            with lock:
                me, options = commander.look(arena, i)
            commander.ask(i, me, options, timeout=300)
            threading.Thread(target=command, args=(i,), daemon=True).start()
        setup('')
    except Exception as error:
        setup(f'{error}. The drivers play on without orders.')


class Driver:
    """The network trained by train.py, in plain numpy."""

    def __init__(self):
        w = np.load(os.path.join(HERE, 'driver.npz'))
        self.layers = [(w[f'pi.{n}.weight'].T, w[f'pi.{n}.bias']) for n in (0, 2, 4)]

    def __call__(self, obs):
        x, self.seen = obs, [obs]
        for n, (weight, bias) in enumerate(self.layers):
            x = x @ weight + bias
            if n < 2:
                x = np.tanh(x)
                self.seen.append(x)
        x[obs[:, CAN_FIRE] == 0, 9] = -1e9
        keys = []
        for part in (x[:, :3], x[:, 3:8], x[:, 8:]):
            p = np.exp(part - part.max(1, keepdims=True))
            self.seen.append(p / p.sum(1, keepdims=True))
            keys.append((part + np.random.gumbel(size=part.shape)).argmax(1))  # by their probability, as in training
        return np.stack(keys, 1).astype(np.int64)

    def scan(self, i):
        """Everything tank i's network sees, thinks and wants, one printable character per number."""
        return (35.5 + 45 * (1 + np.concatenate([layer[i] for layer in self.seen]).clip(-1, 1))).astype(np.uint8).tobytes().decode()


line = np.empty((12, 2))


def ahead(x, y, vx, vy, steps):
    return np.round(line[:corners(arena.v[0], arena.h[0], x, y, vx, vy, steps, line)], 3).tolist()


def ahead_of_gun(i, steps):
    x, y, a = arena.tank[0, i]
    c, s = math.cos(a), math.sin(a)
    return ahead(x + c * MUZZLE, y + s * MUZZLE, c * SHELL_V, s * SHELL_V, steps)


def xray(i, driver):
    """What the page shows of tank i in X-ray mode: the road its order takes, where a shot would go now, and its network."""
    goal, road = goal_cell(arena.dist[0], arena.tank[0], arena.alive[0], arena.power[0], arena.item[0], arena.goal[0], i), [cell_of(*arena.tank[0, i, :2])]
    while goal >= 0 and road[-1] != goal and len(road) < CELLS:
        road.append(int(arena.nxt[0, road[-1], goal]))
    loaded = arena.power[0, i] or shots(arena.shell[0], arena.own[0], arena.kind[0], i)[0] == 0
    return [road, ahead_of_gun(i, 75) if loaded else None, driver.scan(i)]


def shell_line(n):
    """[slot, x, y, owner, kind, whom a missile is after, the way it will fly]"""
    x, y, vx, vy, life = arena.shell[0, n].tolist()
    kind, after = int(arena.kind[0, n]), -1
    if kind == HOMING and life < HOMING_LIFE - HOMING_AFTER:
        after = int(steer(arena.nxt[0], arena.dist[0], arena.tank[0], arena.alive[0], x, y, vx, vy)[2])
    return [n, round(x, 3), round(y, 3), int(arena.own[0, n]), kind, after] + ([ahead(x, y, vx, vy, HZ)] if kind in (NONE, BOMB) else [])


def play_round(driver):
    with lock:
        arena.reset()
        state['round'] += 1
        minds[:] = [None] * TANKS
        for i in range(TANKS):
            arena.goal[0, i] = ATTACK, nearest_enemy(i)
        state['live'] = True
    send('round', **scene())
    keys = np.zeros((TANKS, 3), np.int64)
    ending, clock = None, time.perf_counter()
    while True:
        if not viewers:  # nobody watching means nobody playing: it would only heat the laptop
            time.sleep(0.1)
            clock = time.perf_counter()
            continue
        with lock:
            if arena.clock[0, 0] % STEP == 0:
                for i in range(TANKS):
                    # A dead target or a taken crate voids the order. The driver goes for the closest enemy until the next one.
                    if arena.alive[0, i] and not valid(i) and nearest_enemy(i) is not None:
                        arena.goal[0, i] = ATTACK, nearest_enemy(i)
                keys = driver(arena.observe())
            shell, own, kind, alive = arena.shell[0], arena.own[0], arena.kind[0], arena.alive[0]
            was = {n: (int(own[n]), int(kind[n]), *np.round(shell[n, :2], 3).tolist()) for n in np.flatnonzero(shell[:, 4] > 0).tolist()}
            killer, got, beams = arena.tick(keys)
            now = np.flatnonzero(shell[:, 4] > 0).tolist()
            events = [['fire', int(own[n]), *np.round(shell[n, :2], 3).tolist(), int(kind[n])] for n in now if n not in was and kind[n] != SHARD]
            events += [['burst', i, x, y] for n, (i, k, x, y) in was.items() if k == BOMB and (n not in now or kind[n] != BOMB)]
            events += [['laser', i, np.round(b, 3).tolist()] for i, b in enumerate(beams) if b is not None]
            events += [['got', i, int(got[i])] for i in range(TANKS) if got[i]]
            for i in range(TANKS):
                if killer[i] >= 0:
                    k = int(killer[i]) % TANKS
                    score[k]['own' if k == i else 'kills'] += 1
                    events.append(['kill', i, k, int(killer[i]) // TANKS])
            t = arena.tank[0]
            frame = {
                't': int(arena.clock[0, 0]),
                'k': [[round(t[i, 0], 3), round(t[i, 1], 3), round(t[i, 2], 3), int(arena.power[0, i]) or (2 if arena.burst[0, i] else 0),
                       round(shots(shell, own, kind, i)[0] / SHELL_LIFE, 3), *keys[i].tolist()] if alive[i] else None for i in range(TANKS)],
                's': [shell_line(n) for n in now],
                'c': [[x, y, int(k)] for x, y, k in arena.item[0].tolist() if k],
                'l': [[i, ahead_of_gun(i, 53)] for i in range(TANKS) if alive[i] and arena.power[0, i] == LASER],
            }
            if events:
                frame['e'] = events
            if frame['t'] % STEP == 1:
                frame['x'] = [xray(i, driver) if alive[i] else None for i in range(TANKS)]
            left = int(alive.sum())
        send('frame', **frame)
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
    time.sleep(2.5)


def main():
    if sys.platform == 'win32':  # the models use every core; the game loop must still wake on time
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x8000)
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Page)
    server.daemon_threads = True
    driver = Driver()
    driver(arena.observe())  # compiles the physics before anybody is watching
    arena.tick(np.zeros((TANKS, 3), np.int64))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=wake, daemon=True).start()
    print(f'Turing Tanks: http://localhost:{PORT}', flush=True)
    try:
        while True:
            play_round(driver)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
