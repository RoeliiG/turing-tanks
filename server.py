"""Runs the match and streams it to the page: python server.py"""
import atexit
import ctypes
import json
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
from sim import ATTACK, H, HIDE, HZ, ROUND, STEP, TANKS, W, Arena, cell_of, goal_cell, loaded

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 4177
THINK_EVERY = 2.0  # seconds between orders; the rest of the CPU keeps the game smooth

arena = Arena()
lock = threading.Lock()
viewers = set()
score = [{'wins': 0, 'kills': 0, 'own': 0} for _ in ROSTER]
minds = [None] * TANKS
state = {'round': 0, 'live': False, 'setup': 'Starting Ollama'}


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
    })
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
    return arena.goal[0, i, 0] == HIDE or goal_cell(arena.tank[0], arena.alive[0], arena.item[0], arena.goal[0], i) >= 0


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
        order, took = commander.ask(i, me, options)
        with lock:
            if state['round'] == this_round and arena.alive[0, i]:
                if order:
                    arena.goal[0, i] = order['goal']
                minds[i] = {'order': order and order['name'], 'ms': round(took * 1000),
                            'options': [[o['name'], round(o['p'], 3)] for o in sorted(options, key=lambda o: -o['p'])[:3]]}
                send('mind', i=i, mind=minds[i])
        while time.perf_counter() - started < THINK_EVERY and valid(i) and state['round'] == this_round:
            time.sleep(0.05)


class Driver:
    """The network trained by train.py, in plain numpy."""

    def __init__(self):
        w = np.load(os.path.join(HERE, 'driver.npz'))
        self.layers = [(w[f'pi.{n}.weight'].T, w[f'pi.{n}.bias']) for n in (0, 2, 4)]

    def __call__(self, obs):
        x = obs
        for n, (weight, bias) in enumerate(self.layers):
            x = x @ weight + bias
            if n < 2:
                x = np.tanh(x)
        noise = np.random.gumbel(size=x.shape)  # picks keys by their probability, as in training
        x = x + noise
        return np.stack([x[:, :3].argmax(1), x[:, 3:6].argmax(1), x[:, 6:].argmax(1)], 1).astype(np.int64)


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
            was = arena.power[0].copy(), arena.burst[0].copy(), {n for n in range(len(arena.own[0])) if arena.shell[0, n, 4] > 0}
            killer, got, beams = arena.tick(keys)
            events = [['fire', int(arena.own[0, n]), *np.round(arena.shell[0, n, :2], 3).tolist()] for n in range(len(arena.own[0])) if arena.shell[0, n, 4] > 0 and n not in was[2]]
            events += [['laser', i, np.round(b, 3).tolist()] for i, b in enumerate(beams) if b is not None]
            events += [['got', i, int(got[i])] for i in range(TANKS) if got[i]]
            for i in range(TANKS):
                if killer[i] >= 0:
                    k = int(killer[i])
                    score[k]['own' if k == i else 'kills'] += 1
                    events.append(['kill', i, k])
            t, alive = arena.tank[0], arena.alive[0]
            frame = {
                't': int(arena.clock[0, 0]),
                'k': [[round(t[i, 0], 3), round(t[i, 1], 3), round(t[i, 2], 3), WEAPONS[arena.power[0, i]] or ('burst' if arena.burst[0, i] else ''),
                       loaded(arena.shell[0], arena.own[0], arena.kind[0], i), *keys[i].tolist()] if alive[i] else None for i in range(TANKS)],
                's': [[n, round(b[0], 3), round(b[1], 3), int(arena.own[0, n]), int(arena.kind[0, n])] for n, b in enumerate(arena.shell[0]) if b[4] > 0],
                'c': [[x, y, WEAPONS[int(kind)]] for x, y, kind in arena.item[0].tolist() if kind],
            }
            if events:
                frame['e'] = events
            left = int(alive.sum())
        send('frame', **frame)
        # Like AZ, play on for a moment: the last tank can still be caught by a shell in the air.
        if ending is None and (left <= 1 or arena.clock[0, 0] >= ROUND):
            ending = arena.clock[0, 0] + 3 * HZ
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
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f'Turing Tanks: http://localhost:{PORT}', flush=True)
    try:
        driver = Driver()
        start_ollama()
        pull_models()
        setup('Loading the four models into memory')
        warm = [threading.Thread(target=lambda i=i: commander.ask(i, *commander.look(arena, i), timeout=300)) for i in range(TANKS)]
        [t.start() for t in warm]
        [t.join() for t in warm]
        setup('')
        for i in range(TANKS):
            threading.Thread(target=command, args=(i,), daemon=True).start()
        while True:
            play_round(driver)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        setup(f'Stopped: {error}. Run npm start again.')
        raise


if __name__ == '__main__':
    main()
