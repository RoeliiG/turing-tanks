"""Self-check for the rules, against the numbers measured in the real AZ: python check.py"""
import queue

import numpy as np

import commander
import server
import tactics
from sim import *

np.random.seed(1)
njit(lambda: np.random.seed(1))()  # the rules roll dice of their own. Without this, a check that fails could not be repeated
IDLE = np.zeros((TANKS, 3), np.int64)


def alone(walls=()):
    """An arena without inner walls and with one tank in it."""
    a = Arena()
    a.v[0][:, 1:-1] = 0
    a.h[0][1:-1] = 0
    for row, line in walls:
        a.v[0][row, line] = 1
    a.alive[0, 1:] = 0
    a.gun[0, :, 2] = 10 ** 6  # its own weapon stays out of this
    a.tank[0, 0] = 2.5, 2.5, 0
    return a


def hold(a, seconds, drive=0, turn=0, fire=0):
    keys = IDLE.copy()
    keys[0] = drive, turn, fire
    for _ in range(round(seconds * HZ)):
        a.tick(keys)


# Speeds
a = alone(); hold(a, 1, drive=1); assert abs(a.tank[0, 0, 0] - 4.5) < 1e-6
a = alone(); hold(a, 1, drive=2); assert abs(a.tank[0, 0, 0] - 1.25) < 1e-6
a = alone(); hold(a, 0.5, turn=2); assert abs(np.degrees(a.tank[0, 0, 2]) - 125) < 1e-6
a = alone(); hold(a, 0.5, turn=4); assert abs(np.degrees(a.tank[0, 0, 2]) - 125 / 3) < 1e-6  # taps

# Walls: driving in stops the tank dead, turning on the spot can be blocked too, and backing off frees it.
a = alone([(2, 4)]); hold(a, 1.0, drive=1); x = a.tank[0, 0, 0]
assert 3.5 < x <= 4 - HALF_WALL - TIP and a.stuck[0, 0]
hold(a, 3, drive=1); assert a.tank[0, 0, 0] == x and a.tank[0, 0, 1] == 2.5
hold(a, 0.2, drive=2); assert a.tank[0, 0, 0] < x - 0.2 and not a.stuck[0, 0]
a = alone(); a.tank[0, 0] = [2.5, 0.29, 0]; hold(a, 1, turn=1); held = a.tank[0, 0, 2]
assert a.stuck[0, 0], 'the barrel cannot swing through a wall'
hold(a, 1, turn=1); assert a.tank[0, 0, 2] == held
hold(a, 1 / HZ, turn=2); assert not a.stuck[0, 0] and a.tank[0, 0, 2] != held

# Shells: mirror bounces at constant speed for exactly 10 seconds, and they never enter a wall.
a = Arena()
for game in range(200):
    a.reset(); a.alive[0] = 0
    x, y = np.random.randint(W) + 0.5, np.random.randint(H) + 0.5
    angle, speed = np.random.random() * 7, [SHELL_V, BULLET_V][game % 2]
    vx, vy = np.cos(angle) * speed, np.sin(angle) * speed
    for _ in range(SHELL_LIFE):
        px, py = x, y
        x, y, vx, vy = fly(a.v[0], a.h[0], x, y, vx, vy)
        assert not solid(a.v[0], a.h[0], x, y, SHELL_R - 1e-9), 'shell inside a wall'
        assert sees(a.v[0], a.h[0], px, py, x, y), 'shell went through a wall'
        assert abs(np.hypot(vx, vy) - speed) < 1e-9
    # Predicting a flight in straight pieces has to end up in the same place as flying it.
    ahead, left = (x, y, vx, vy), 75
    while left:
        *ahead, ticks = glide(a.v[0], a.h[0], *ahead)
        ticks = min(ticks, left)
        ahead[0], ahead[1], left = ahead[0] + ticks * ahead[2], ahead[1] + ticks * ahead[3], left - ticks
    for _ in range(75):
        x, y, vx, vy = fly(a.v[0], a.h[0], x, y, vx, vy)
    assert np.allclose(ahead, (x, y, vx, vy), atol=1e-6), 'the prediction is off'

# The arena builds up: open, then a few walls that look the same from both sides, then a maze. There is always a way from everywhere to everywhere.
for field, games, least, most in ((0, 1, 0, 0), (1, 5000, 2, 8), (2, 50, 10, 45)):  # so many with a few walls, because only one in 2,700 shuts off a cell
    for game in range(games):
        a.reset(field=field); v, h = a.v[0], a.h[0]
        assert least <= v[:, 1:-1].sum() + h[1:-1].sum() <= most and a.dist[0].max() < 99 and v[:, [0, -1]].all() and h[[0, -1]].all()
        assert field == 2 or (v == v[::-1, ::-1]).all() and (h == h[::-1, ::-1]).all()

# A shell a second, for as long as fire is held.
flying = lambda a, k: ((a.shell[0, :, 4] > 0) & (a.kind[0] == k)).sum()
a = alone(); a.tank[0, 0, 2] = 0.3
keys = IDLE.copy(); keys[0, 2] = 1
fired = 0
for t in range(5 * QUICK):
    before = flying(a, NONE)
    a.tick(keys); a.alive[0, 0] = 1
    fired += flying(a, NONE) > before
assert fired == 5, fired

# A weapon that is charged goes off once, and then it charges again. A laser lights up its line first, and its tank cannot turn meanwhile.
a = alone(); a.alive[0, 1] = 1; a.tank[0, 1] = 6.5, 2.5, 0; a.gun[0, 0] = 0, LASER, 2; hold(a, 2 / HZ); assert a.power[0, 0] == LASER
hold(a, 1 / HZ, fire=1); hold(a, (SPIN - 2) / HZ, turn=1); assert a.power[0, 0] == LASER and a.tank[0, 0, 2] == 0 and a.alive[0, 1]
a.observe(); assert a.obs[0, 1, AT_DODGE] == min(1, 1 / DODGE) and a.obs[0, 1, AT_DODGE:AT_DODGE + 9].max() < 1, 'a lit laser is a danger that a driver sees'
hold(a, 1 / HZ); assert a.power[0, 0] == NONE and not a.alive[0, 1]
hold(a, (CHARGE[LASER] - 1) / HZ); assert a.power[0, 0] == NONE; hold(a, 1 / HZ); assert a.power[0, 0] == LASER
a.power[0, 0], a.goal[0, 0, 0] = NONE, HIDE  # in hiding it charges faster
hold(a, (CHARGE[LASER] // HASTE - 1) / HZ); assert a.power[0, 0] == NONE; hold(a, 1 / HZ); assert a.power[0, 0] == LASER

# Nobody opens fire in hiding, whoever drives. A bomb that is out already may still be burst.
a = alone(); a.goal[0, 0, 0] = HIDE; hold(a, 2, fire=1); assert flying(a, NONE) == 0, 'fired while hiding'
a = alone(); a.power[0, 0] = BOMB; hold(a, 1 / HZ, fire=1); hold(a, 1); a.goal[0, 0, 0] = HIDE; hold(a, 1 / HZ, fire=1); assert flying(a, SHARD) == SHARDS

# A destroyed tank takes its neighbours along, one after the other, but not through a wall and not from afar.
def blast(at, walls=()):
    a = alone(walls); a.alive[0] = 1; a.tank[0, :, 1:] = 2.5, 0; a.tank[0, :, 0] = at
    put(a.shell[0], a.own[0], a.kind[0], 3, NONE, at[0] - 0.3, 2.5, 0, SHELL_V, 99); killer = a.tick(IDLE)[0]
    return a.alive[0].tolist(), (killer // TANKS % KINDS).tolist()
assert blast([2.5, 3.6, 4.8, 8.5]) == ([0, 0, 0, 1], [NONE, BLOWN, BLOWN, (-1 // TANKS) % KINDS])
assert blast([2.5, 4.5, 6.5, 8.5])[0] == [0, 1, 1, 1] and blast([2.5, 3.6, 6.5, 8.5], [(2, 3)])[0] == [0, 1, 1, 1]

# A bomb waits for a second press, then fills the air with shards. A missile finds somebody, often the one who fired it.
a = alone(); a.power[0, 0] = BOMB; hold(a, 1 / HZ, fire=1); hold(a, 1); assert flying(a, BOMB) == 1 and flying(a, SHARD) == 0
hold(a, 1 / HZ, fire=1); assert flying(a, BOMB) == 0 and flying(a, SHARD) == SHARDS
caught = 0
for game in range(40):
    a = Arena(); a.power[0, 0] = HOMING; hold(a, 1 / HZ, fire=1)
    if flying(a, HOMING):
        hold(a, 10); caught += a.alive[0].sum() < TANKS
    else:
        caught += 1  # it hit a wall point blank and came straight back
assert caught > 30, caught

# Random driving never puts a tank in a wall, and shooting a wall point blank is suicide, as in AZ.
a = Arena()
for game in range(40):
    a.reset()
    for _ in range(300):
        a.tick(np.stack([np.random.randint(0, 3, TANKS), np.random.randint(0, 5, TANKS), np.random.randint(0, 2, TANKS)], 1))
        for i in range(TANKS):
            assert not tank_blocked(a.v[0], a.h[0], *a.tank[0, i])
a = alone([(2, 4)]); hold(a, 1, drive=1); hold(a, 0.5, fire=1); assert not a.alive[0, 0]

# The simulator and the commander's report must agree on which rule counts, whatever a coach may write.
a, seen = Arena(32), 0
a.advance(np.zeros((32, TANKS, 3), np.int64))
for t in range(400):
    a.advance(np.stack([np.random.randint(0, 3, (32, TANKS)), np.random.randint(0, 5, (32, TANKS)), np.random.randint(0, 2, (32, TANKS))], 2))
    for e in np.flatnonzero(a.alive.sum(1) > 1) if t % 5 == 0 else ():
        i, tactic = np.random.choice(np.flatnonzero(a.alive[e])), tactics.whole(np.random.randint(0, (len(tactics.IF), len(tactics.IF), len(tactics.DO)), (np.random.randint(1, RULES), 3)))
        counts = command(a.dist[e], a.tank[e], a.alive[e], a.power[e], a.gun[e], np.array(tactic), np.eye(RULES).cumsum(1), i, a.answer[e])
        rules = tactics.lines(tactic)
        told, same, means = commander.look(a, i, rules, e)
        assert counts == same and means[counts][0] == tuple(a.answer[e, i]), (tactics.say(tactic), told, counts, same, means, a.answer[e, i])
        seen |= 1 << counts
        if e == 0:
            assert tactics.orders(tactics.bare(tactic)) == tactics.orders(tactic), 'tidied up, the tactics mean something else'
assert seen > 7, seen  # not always the first one
# Only the game's own page may send keys, on whatever port Docker shows it. No other website that is open in the same browser may.
assert server.ours('localhost:4177', 'http://localhost:4177') and server.ours('127.0.0.1:8080', 'http://127.0.0.1:8080')
assert not any(server.ours(*x) for x in (('localhost:4177', 'http://localhost:3000'), ('evil.example:4177', 'http://evil.example:4177'), ('localhost:4177', None), ('', None)))

# The score starts at zero with the first round that everybody plays under a commander.
server.viewers.add(queue.Queue())  # somebody has to watch, or the match stands still
server.wheel['me'] = [0, [0, 0, 0], [0, 0, 0]]  # at the wheel of tank 0, without touching a key. So it can't shoot itself
server.READY, server.BREAK, server.HZ = (0, 0), 0, 1e9
server.lay_out()
def win():
    server.arena.alive[0, 1:] = False
    server.play_round()
    return server.score[0]['wins']
assert (win(), win()) == (1, 2)
server.state['reset'] = True
assert (win(), win()) == (1, 2), server.score

print('ok: speeds, walls, arenas, bounces, predictions, reloading, charging, blasts, bombs, missiles and the rules of the coaches all behave')
