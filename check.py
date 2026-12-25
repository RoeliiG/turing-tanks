"""Self-check for the rules, against the numbers measured in the real AZ: python check.py"""
import numpy as np

import commander
import tactics
from sim import *
from sim import fly, glide, solid, tank_blocked, sees

np.random.seed(1)
IDLE = np.zeros((TANKS, 3), np.int64)


def alone(walls=()):
    """An arena without inner walls and with one tank in it."""
    a = Arena()
    a.v[0][:, 1:-1] = 0
    a.h[0][1:-1] = 0
    for row, line in walls:
        a.v[0][row, line] = 1
    a.alive[0, 1:] = 0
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

# One shell per tank: holding fire does nothing until the first one is gone, then the next leaves at once.
flying = lambda a, k: ((a.shell[0, :, 4] > 0) & (a.kind[0] == k)).sum()
a = alone(); a.tank[0, 0, 2] = 0.3
keys = IDLE.copy(); keys[0, 2] = 1
fired = 0
for t in range(SHELL_LIFE + 5):
    before = a.shell[0, :, 4].max()
    a.tick(keys); a.alive[0, 0] = 1; a.item[:] = 0
    assert flying(a, NONE) <= 1
    fired += a.shell[0, :, 4].max() > before
assert fired == 2, fired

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
a = Arena(); worst = 0
for game in range(40):
    a.reset()
    for _ in range(300):
        a.tick(np.stack([np.random.randint(0, 3, TANKS), np.random.randint(0, 5, TANKS), np.random.randint(0, 2, TANKS)], 1))
        for i in range(TANKS):
            assert not tank_blocked(a.v[0], a.h[0], *a.tank[0, i])
a = alone([(2, 4)]); hold(a, 1, drive=1); a.item[:] = 0; hold(a, 0.5, fire=1); assert not a.alive[0, 0]

# The simulator and the commander's report must agree on which rule counts, whatever a coach may write.
a, seen = Arena(32), 0
a.advance(np.zeros((32, TANKS, 3), np.int64))
for t in range(400):
    a.advance(np.stack([np.random.randint(0, 3, (32, TANKS)), np.random.randint(0, 5, (32, TANKS)), np.random.randint(0, 2, (32, TANKS))], 2))
    for e in np.flatnonzero(a.alive.sum(1) > 1) if t % 5 == 0 else ():
        i, tactic = np.random.choice(np.flatnonzero(a.alive[e])), tactics.whole(np.random.randint(0, (11, 11, 4), (np.random.randint(1, RULES), 3)))
        counts = command(a.dist[e], a.tank[e], a.alive[e], a.power[e], a.shell[e], a.own[e], a.kind[e], a.item[e], np.array(tactic), np.eye(RULES).cumsum(1), i, a.answer[e])
        rules = tactics.lines(tactic)
        told, same, means = commander.look(a, i, rules, e)
        assert counts == same and means[counts][0] == tuple(a.answer[e, i]), (tactics.say(tactic), told, counts, same, means, a.answer[e, i])
        seen |= 1 << counts
assert seen > 7, seen  # not always the first one
print('ok: speeds, walls, bounces, predictions, the one-shell rule, bombs, missiles and the rules of the coaches all behave')
