"""Records a match for the page on GitHub, where no server runs. While the game is on: python record.py <rounds> [port]"""
import gzip
import json
import os
import sys
import time
import urllib.request

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'match.json.gz')


def listen(port):
    for line in urllib.request.urlopen(f'http://127.0.0.1:{port}/events', timeout=300):  # the very first start of the game takes a while
        if line.startswith(b'data: '):
            yield line[6:].decode().strip(), json.loads(line[6:])


def thin(m, senses, kept):
    """The networks at work are three quarters of a recording. Every picture of them is used twice, because gzip packs a repeated one into nothing."""
    kept['old'] = not kept.get('old', True)
    for i, x in enumerate(m['x']):
        if x:
            if not (kept['old'] and i in kept):
                kept[i] = x[4][senses:]
            x[4] = x[4][:senses] + kept[i]
    return json.dumps(m, separators=(',', ':'))


def main():
    rounds, port = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4177
    for _, m in listen(port):
        if m['type'] in ('hello', 'setup'):
            setup = m['setup'] if m['type'] == 'hello' else m['text']
            print(setup or 'Every model is awake. Waiting for the next round.', flush=True)
        elif m['type'] == 'round' and not setup:
            break
    messages, start, done, gap, kept = [], None, 0, 0, {}
    for data, m in listen(port):  # one more visitor, because what a page gets first is a hello
        start = start or time.perf_counter()
        at = round((time.perf_counter() - start) * 1000)
        if m['type'] == 'frame':
            gap, last = max(gap, at - last if m['t'] > 2 else 0), at  # after the first one a round waits for its orders
            data = thin(m, senses, kept) if 'x' in m else data
        elif m['type'] == 'over':
            done += 1
            print(f'{done} of {rounds} rounds, {at // 1000} s', flush=True)
        elif m['type'] in ('hello', 'round'):
            last, senses = at, m['brain']['sizes'][0] if m['type'] == 'hello' else senses
            if done == rounds:  # the break after the last round ends here
                break
        messages.append([at, data])
    else:
        sys.exit('The game stopped before the last round was over. Nothing was written.')
    with gzip.open(OUT, 'wt') as file:
        json.dump({'length': at, 'messages': messages}, file)
    print(f'{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB. Longest wait for a frame: {gap} ms, and up to 150 goes unnoticed.')


if __name__ == '__main__':
    main()
