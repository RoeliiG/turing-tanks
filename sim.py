"""The rules of the arena. Training and the live game both run this file. How tanks drive, bounce and shoot was measured from AZ on y8.com.

A shell a second, a weapon of its own for every tank that charges up on the side, and a destroyed tank takes along whoever is too close. Units are maze cells, radians and ticks.
One Arena holds many games side by side so training is fast; the live server uses an Arena of one.
"""
import numpy as np
from numba import njit, prange

W, H = 10, 6
CELLS = W * H
HZ = 30
STEP = 3  # ticks per decision, so the driver presses keys 10 times a second
TANKS = 4

FORWARD, BACK, TURN = 2.0 / HZ, 1.25 / HZ, np.radians(250) / HZ
HALF_WALL = 0.0475
BODY_L, BODY_W = 0.235, 0.185  # half sizes
TIP, BARREL_W = 0.34, 0.05  # the barrel is fixed to the hull and hits walls like the rest of the tank
SHELL_R = 0.045
REACH = np.hypot(BODY_L, BODY_W) + SHELL_R  # farther than this from a tank's middle, a shell cannot touch it
MUZZLE = TIP - SHELL_R - 0.005  # inside the barrel, so a shell can never start inside a wall
SHELL_V, SHELL_LIFE, QUICK = 2.27 / HZ, 10 * HZ, HZ  # QUICK: ticks until a gun is loaded again
RELOAD = 6
SLOTS = 160  # everything flying in one game: x, y, vx, vy, ticks left, bounces so far

# What a tank can hold, which is also the kind of whatever flies. Shards only come out of a bomb.
NONE, LASER, GATLING, HOMING, BOMB, SHARD, BLOWN = range(7)  # BLOWN is no weapon: that tank went up with the one next to it
KINDS = 7
RADIUS = np.array([0.045, 0.045, 0.025, 0.045, 0.065, 0.03])
SPIN, BURST, BULLET_V, BULLET_LIFE = 12, 15, 3.2 / HZ, 4 * HZ  # SPIN: ticks until a gatling is up to speed, and in which a laser lights up its line before it burns
HOMING_AFTER, HOMING_LIFE, HOMING_TURN = int(2.1 * HZ), 10 * HZ, np.radians(220) / HZ
SHARDS, SHARD_LIFE = 12, 3 * HZ
LASER_STEPS = 150
CHARGE = np.array([0, 360, 150, 120, 360, 0, 0])  # ticks until a tank's own weapon is ready again
HASTE = 3  # and while the order is to hide, it loads so many times as fast. Without that, shooting is always the best plan and tactics hardly matter
BLAST = 1.5  # a destroyed tank blows up, and everybody within so many cells goes with it, unless there is a wall between them
RING = 3.5  # how far a tank stays from the one it snipes at
ROUND, AFTER = 75 * HZ, 3 * HZ  # like AZ, play on after the last kill: the winner can still be caught

RUSH, SNIPE, HIDE = range(3)  # the orders: at the closest enemy, keep a distance and shoot at it, or get away from everybody without firing

# Where each group of numbers starts in what a driver sees. observe() fills them in.
RAYS, FOE, NEAR_SHELLS, THREAT, AIMS = 16, 17, 5, 9, 7
AT_BLOCK = RAYS
AT_GUN = AT_BLOCK + 4
CAN_FIRE = AT_GUN + 1
AT_FUSE = AT_GUN + 8
AT_ORDER = AT_FUSE + 3
AT_WAY = AT_ORDER + 3
AT_FOES = AT_WAY + 3
AT_THREATS = AT_FOES + FOE * (TANKS - 1)
AT_AIM = AT_THREATS + THREAT * NEAR_SHELLS
AT_DODGE = AT_AIM + 3 * AIMS
AT_LATER = AT_DODGE + 9
AT_ARMS = AT_LATER + 9
AT_HUNT = AT_ARMS + 6
AT_HABIT = AT_HUNT + 3
AT_BANK = AT_HABIT + 2
OBS = AT_BANK + RAYS
FORESEE, DODGE = 45, 24  # how many ticks a driver sees ahead, and how many of them it has to act on right away
REACT = 10  # ticks before a driver notices somebody else's shot, about as long as a person needs. Without it long shots never land.


# ---- walls. v[y, x] is the wall on grid line x beside row y; h[y, x] the wall on grid line y over column x.

@njit(cache=True)
def make_maze(v, h, nxt, dist, field):
    """field: 0 is open, 1 has a few walls, 2 is a maze."""
    v[:] = 1
    h[:] = 1
    seen = np.zeros((H, W), np.uint8)
    stack = [(0, 0)]
    seen[0, 0] = 1
    while stack:
        x, y = stack[-1]
        options = [(dx, dy) for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0))
                   if 0 <= x + dx < W and 0 <= y + dy < H and not seen[y + dy, x + dx]]
        if not options:
            stack.pop()
            continue
        dx, dy = options[np.random.randint(len(options))]
        if dx:
            v[y, max(x, x + dx)] = 0
        else:
            h[max(y, y + dy), x] = 0
        seen[y + dy, x + dx] = 1
        stack.append((x + dx, y + dy))
    # AZ's mazes are open, with several ways round.
    for y in range(H):
        for x in range(1, W):
            if np.random.random() < 0.4:
                v[y, x] = 0
    for y in range(1, H):
        for x in range(W):
            if np.random.random() < 0.4:
                h[y, x] = 0
    if field < 2:
        v[:, 1:W] = 0
        h[1:H] = 0
        for _ in range(4 * field):  # each with its mirror image, so that no corner is better than another
            if np.random.random() < 0.5:
                x, y = np.random.randint(2, W - 1), np.random.randint(1, H - 1)
                v[y, x] = v[H - 1 - y, W - x] = 1
            else:
                x, y = np.random.randint(1, W - 1), np.random.randint(2, H - 1)
                h[y, x] = h[H - y, W - 1 - x] = 1
    # Shortest routes between all cells: nxt[a, b] is the cell to enter next on the way from a to b.
    queue = np.empty(CELLS, np.int64)
    for goal in range(CELLS):
        for c in range(CELLS):
            dist[c, goal] = 99
        dist[goal, goal] = 0
        nxt[goal, goal] = goal
        queue[0] = goal
        head, tail = 0, 1
        while head < tail:
            c = queue[head]
            head += 1
            cx, cy = c % W, c // W
            for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < W and 0 <= ny < H):
                    continue
                if (v[cy, max(cx, nx)] if dx else h[max(cy, ny), cx]):
                    continue
                n = ny * W + nx
                if dist[n, goal] == 99:
                    dist[n, goal] = dist[c, goal] + 1
                    nxt[n, goal] = c
                    queue[tail] = n
                    tail += 1


@njit(cache=True)
def solid(v, h, x, y, r):
    """Does a shell of half-width r at (x, y) overlap a wall?"""
    reach = HALF_WALL + r
    if reach + 1e-9 < x - int(x) < 1 - reach - 1e-9 and reach + 1e-9 < y - int(y) < 1 - reach - 1e-9:
        return False  # in the open middle of a cell, as most of the time
    g = int(np.floor(x + 0.5))
    if abs(x - g) < reach and 0 <= g <= W:
        for row in range(int(np.floor(y - reach)), int(np.floor(y + reach)) + 1):
            if 0 <= row < H and v[row, g]:
                return True
    g = int(np.floor(y + 0.5))
    if abs(y - g) < reach and 0 <= g <= H:
        for col in range(int(np.floor(x - reach)), int(np.floor(x + reach)) + 1):
            if 0 <= col < W and h[g, col]:
                return True
    return False


@njit(cache=True)
def box_hits_wall(cx, cy, c, s, hl, hw, wx, wy, whx, why):
    """Separating axis test: a turned box against an upright wall."""
    dx, dy = wx - cx, wy - cy
    ac, as_ = abs(c), abs(s)
    return (abs(dx) < whx + hl * ac + hw * as_ and abs(dy) < why + hl * as_ + hw * ac
            and abs(dx * c + dy * s) < hl + whx * ac + why * as_
            and abs(-dx * s + dy * c) < hw + whx * as_ + why * ac)


@njit(cache=True)
def tank_blocked(v, h, x, y, a):
    return blocked(v, h, x, y, np.cos(a), np.sin(a))


@njit(cache=True)
def blocked(v, h, x, y, c, s):
    """Does a tank at (x, y), pointing along (c, s), overlap a wall?"""
    half = TIP / 2
    bx, by = x + c * half, y + s * half
    for g in range(max(0, int(np.ceil(x - 0.42))), min(W, int(np.floor(x + 0.42))) + 1):
        for row in range(max(0, int(np.floor(y - 0.42))), min(H - 1, int(np.floor(y + 0.42))) + 1):
            if v[row, g] and (box_hits_wall(x, y, c, s, BODY_L, BODY_W, g, row + 0.5, HALF_WALL, 0.5 + HALF_WALL)
                              or box_hits_wall(bx, by, c, s, half, BARREL_W, g, row + 0.5, HALF_WALL, 0.5 + HALF_WALL)):
                return True
    for g in range(max(0, int(np.ceil(y - 0.42))), min(H, int(np.floor(y + 0.42))) + 1):
        for col in range(max(0, int(np.floor(x - 0.42))), min(W - 1, int(np.floor(x + 0.42))) + 1):
            if h[g, col] and (box_hits_wall(x, y, c, s, BODY_L, BODY_W, col + 0.5, g, 0.5 + HALF_WALL, HALF_WALL)
                              or box_hits_wall(bx, by, c, s, half, BARREL_W, col + 0.5, g, 0.5 + HALF_WALL, HALF_WALL)):
                return True
    return False


# ---- shells

@njit(cache=True)
def fly(v, h, x, y, vx, vy):
    """One tick of flight. A bounce is a perfect mirror off the wall's face, however fast the shell goes."""
    reach = HALF_WALL + SHELL_R
    nx = x + vx
    if solid(v, h, nx, y, SHELL_R):
        g = np.floor(nx + 0.5)
        nx = 2 * (g - reach if vx > 0 else g + reach) - nx
        vx = -vx
    ny = y + vy
    if solid(v, h, nx, ny, SHELL_R):
        g = np.floor(ny + 0.5)
        ny = 2 * (g - reach if vy > 0 else g + reach) - ny
        vy = -vy
    return nx, ny, vx, vy


@njit(cache=True)
def hull(dx, dy, c, s):
    """Distance from a point to a tank's hull, the point given from the tank's centre."""
    a = max(abs(dx * c + dy * s) - BODY_L, 0.0)
    b = max(abs(-dx * s + dy * c) - BODY_W, 0.0)
    return np.sqrt(a * a + b * b)


@njit(cache=True)
def struck(tank, alive, x, y, r):
    """Who is hit there. Tanks can stand on top of each other: then it is the one whose middle is closest."""
    who, best = -1, 0.4 ** 2
    for j in range(TANKS):
        dx, dy = x - tank[j, 0], y - tank[j, 1]
        if alive[j] and dx * dx + dy * dy < best and hull(dx, dy, np.cos(tank[j, 2]), np.sin(tank[j, 2])) < r:
            who, best = j, dx * dx + dy * dy
    return who


@njit(cache=True)
def trace(v, h, tank, alive, i, a, speed, steps, path):
    """Follow a shot from tank i until it hits someone. Returns (who, ticks, corners written to path)."""
    x, y = tank[i, 0] + np.cos(a) * MUZZLE, tank[i, 1] + np.sin(a) * MUZZLE
    vx, vy = np.cos(a) * speed, np.sin(a) * speed
    n = 0
    path[0, 0], path[0, 1] = x, y
    for t in range(1, steps + 1):
        x, y, ax, ay = fly(v, h, x, y, vx, vy)
        if (ax != vx or ay != vy) and n < len(path) - 2:
            n += 1
            path[n, 0], path[n, 1] = x, y
        vx, vy = ax, ay
        j = struck(tank, alive, x, y, SHELL_R)
        if j >= 0:
            path[n + 1, 0], path[n + 1, 1] = x, y
            return j, t, n + 2
    path[n + 1, 0], path[n + 1, 1] = x, y
    return -1, steps, n + 2


@njit(cache=True)
def corners(v, h, x, y, vx, vy, steps, path):
    """The line something flying will draw, as its corners. Only for showing it on the page."""
    n = 0
    path[0, 0], path[0, 1] = x, y
    for _ in range(steps):
        x, y, ax, ay = fly(v, h, x, y, vx, vy)
        if (ax != vx or ay != vy) and n < len(path) - 2:
            n += 1
            path[n, 0], path[n, 1] = x, y
        vx, vy = ax, ay
    path[n + 1, 0], path[n + 1, 1] = x, y
    return n + 2


@njit(cache=True)
def cell_of(x, y):
    return min(H - 1, max(0, int(y))) * W + min(W - 1, max(0, int(x)))


@njit(cache=True)
def put(shell, own, kind, i, k, x, y, a, speed, life):
    for n in range(SLOTS):
        if shell[n, 4] <= 0:
            shell[n, 0], shell[n, 1], shell[n, 2], shell[n, 3], shell[n, 4], shell[n, 5] = x, y, np.cos(a) * speed, np.sin(a) * speed, life, 0
            own[n], kind[n] = i, k
            return


@njit(cache=True)
def shoot(shell, own, kind, tank, i, k, a, speed, life):
    put(shell, own, kind, i, k, tank[i, 0] + np.cos(a) * MUZZLE, tank[i, 1] + np.sin(a) * MUZZLE, a, speed, life)


@njit(cache=True)
def explode(shell, own, kind, n):
    x, y = shell[n, 0], shell[n, 1]
    shell[n, 4] = 0
    for s in range(SHARDS):
        put(shell, own, kind, own[n], SHARD, x, y, (s + np.random.random()) * 2 * np.pi / SHARDS, (1.6 + 1.6 * np.random.random()) / HZ,
            SHARD_LIFE * (0.6 + 0.4 * np.random.random()))


@njit(cache=True)
def shots(gun, shell, own, kind, i):
    """Ticks until tank i can shoot again, and the slot of its bomb waiting to be set off, or -1."""
    left, bomb = gun[i, 0], -1
    for n in range(SLOTS):
        if shell[n, 4] > 0 and own[n] == i and kind[n] == BOMB:
            left, bomb = max(left, int(shell[n, 4])), n
    return left, bomb


@njit(cache=True)
def way(dist, x, y, to_x, to_y):
    """How far it is by road, in cells. The straight line decides between two that are equally far:
    otherwise the first tank in the list would be everybody's favourite target."""
    return dist[cell_of(x, y), cell_of(to_x, to_y)] + np.hypot(to_x - x, to_y - y) / 100


@njit(cache=True)
def steer(nxt, dist, tank, alive, x, y, vx, vy):
    """A missile hunts whoever is nearest by road, the tank that fired it included."""
    here, best, target = cell_of(x, y), 99.0, -1
    for j in range(TANKS):
        if alive[j] and way(dist, x, y, tank[j, 0], tank[j, 1]) < best:
            best, target = way(dist, x, y, tank[j, 0], tank[j, 1]), j
    if target < 0:
        return vx, vy, target
    tx, ty = tank[target, 0], tank[target, 1]
    if cell_of(tx, ty) != here:
        c = nxt[here, cell_of(tx, ty)]
        tx, ty = c % W + 0.5, c // W + 0.5
    turn = np.arctan2(ty - y, tx - x) - np.arctan2(vy, vx)
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    turn = min(HOMING_TURN, max(-HOMING_TURN, turn))
    c, s = np.cos(turn), np.sin(turn)
    return vx * c - vy * s, vx * s + vy * c, target


# ---- one game

@njit(cache=True)
def reset(v, h, nxt, dist, tank, alive, power, burst, wait, stuck, move, shell, clock, gun, field):
    make_maze(v, h, nxt, dist, field)
    while dist.max() == 99:  # a few walls can shut off a cell, and whoever starts in there never gets out
        make_maze(v, h, nxt, dist, field)
    used = np.random.permutation(CELLS)
    n = 0
    for i in range(TANKS):
        # Random cells and headings like AZ, but never a start right next to somebody.
        while True:
            c = used[n]
            n += 1
            if n >= CELLS - 1:
                break
            near = False
            for j in range(i):
                near = near or dist[c, cell_of(tank[j, 0], tank[j, 1])] < 3
            if not near:
                break
        tank[i, 0], tank[i, 1], tank[i, 2] = c % W + 0.5, c // W + 0.5, np.random.random() * 2 * np.pi
    alive[:] = 1
    power[:] = 0
    burst[:] = 0
    wait[:] = 0
    stuck[:] = 0
    move[:] = 0
    shell[:, 4] = 0
    clock[:] = 0
    weapon = np.random.permutation(4) + LASER  # every round has all four, and nobody keeps the best one
    for i in range(TANKS):
        gun[i, 0], gun[i, 1], gun[i, 2] = 0, weapon[i], CHARGE[weapon[i]] // 2


@njit(cache=True)
def lean(keys, i):
    """Which way tank i's keys push it: forward or back, right or left. A tap counts half."""
    return (0.0, 1.0, -1.0)[keys[i, 0]], (0.0, -1.0, 1.0, -0.5, 0.5)[keys[i, 1]]


@njit(cache=True)
def tick(v, h, nxt, dist, tank, alive, power, burst, wait, stuck, move, shell, own, kind, clock, gun, goal, keys, killer, got, beam, beam_n):
    """keys[i] = (0 idle, 1 forward, 2 back), (0 straight, 1 left, 2 right, 3 tap left, 4 tap right), fire.

    Keys are held for STEP ticks. A tap turns on the first of them only: 8 degrees instead of 25, which is what aiming takes.
    killer[i] = whoever got tank i + TANKS * (the kind of shot + KINDS * how often it had bounced)."""
    clock[0] += 1
    first = clock[0] % STEP == 1
    for i in range(TANKS):
        if not alive[i]:
            continue
        x, y, a = tank[i]
        stuck[i] = 0
        if first:
            go, side = lean(keys, i)
            move[i, 2], move[i, 3] = 0.3 * move[i, 2] + 0.7 * go, 0.3 * move[i, 3] + 0.7 * side
        turn = keys[i, 1]
        if turn > 2:
            turn = turn - 2 if first else 0
        if burst[i] and power[i] == LASER:
            turn = 0  # its line is lit, and everybody has seen where it will burn
        # Touching a wall cancels the whole move. Nothing slides: you have to turn away or back off.
        if turn:
            na = a + (TURN if turn == 2 else -TURN)
            if tank_blocked(v, h, x, y, na):
                stuck[i] = 1
            else:
                a = tank[i, 2] = na % (2 * np.pi)
        if keys[i, 0]:
            d = FORWARD if keys[i, 0] == 1 else -BACK
            nx, ny = x + np.cos(a) * d, y + np.sin(a) * d
            if tank_blocked(v, h, nx, ny, a):
                stuck[i] = 1
            else:
                tank[i, 0], tank[i, 1] = nx, ny
        move[i, 0] += 0.15 * (tank[i, 0] - x - move[i, 0])
        move[i, 1] += 0.15 * (tank[i, 1] - y - move[i, 1])
        wait[i], gun[i, 0] = max(0, wait[i] - 1), max(0, gun[i, 0] - 1)
        if power[i] == NONE and burst[i] == 0:
            gun[i, 2] -= HASTE if goal[i, 0] == HIDE else 1
            if gun[i, 2] <= 0:
                power[i] = got[i] = gun[i, 1]
                gun[i, 2] = CHARGE[gun[i, 1]]

    for i in range(TANKS):  # nobody dies until everybody has fired, so two lasers on one tick both count
        if not alive[i]:
            continue
        a = tank[i, 2]
        if keys[i, 2] and wait[i] == 0 and burst[i] == 0:
            left, bomb = shots(gun, shell, own, kind, i)
            if bomb >= 0:
                explode(shell, own, kind, bomb)
                wait[i] = RELOAD
            elif goal[i, 0] != HIDE and (power[i] or left == 0):  # the network cannot do it anyway, see CAN_FIRE, but a person could
                wait[i], gun[i, 0] = RELOAD, QUICK
                if power[i] == LASER:
                    burst[i] = SPIN
                elif power[i] == GATLING:
                    burst[i], power[i] = SPIN + BURST * 2, NONE
                else:
                    shoot(shell, own, kind, tank, i, power[i], a, SHELL_V, HOMING_LIFE if power[i] == HOMING else SHELL_LIFE)
                    power[i] = NONE
        if burst[i]:
            burst[i] -= 1
            if power[i] == LASER:
                if burst[i] == 0:
                    hit, _, beam_n[i] = trace(v, h, tank, alive, i, a, SHELL_V, LASER_STEPS, beam[i])
                    if hit >= 0:
                        killer[hit] = i + TANKS * (LASER + KINDS * (beam_n[i] - 2))
                    power[i] = NONE
            elif burst[i] < BURST * 2 and burst[i] % 2 == 0:
                shoot(shell, own, kind, tank, i, GATLING, a + (np.random.random() - 0.5) * 0.2, BULLET_V, BULLET_LIFE)

    for n in range(SLOTS):
        if shell[n, 4] <= 0:
            continue
        x, y, vx, vy, life, bounces = shell[n]
        if kind[n] == HOMING and life < HOMING_LIFE - HOMING_AFTER:
            vx, vy, _ = steer(nxt, dist, tank, alive, x, y, vx, vy)
        x, y, ax, ay = fly(v, h, x, y, vx, vy)
        bounces += ax != vx or ay != vy
        shell[n, 0], shell[n, 1], shell[n, 2], shell[n, 3], shell[n, 4], shell[n, 5] = x, y, ax, ay, life - 1, bounces
        hit = struck(tank, alive, x, y, RADIUS[kind[n]])
        if hit >= 0 and killer[hit] < 0:
            killer[hit] = own[n] + TANKS * (kind[n] + KINDS * int(bounces))
            shell[n, 4] = 0
        if kind[n] == BOMB and shell[n, 4] <= 0:
            explode(shell, own, kind, n)
    gone = np.zeros(TANKS, np.int64)  # 1: blows up now, 2: has blown up
    for i in range(TANKS):
        if alive[i] and killer[i] >= 0:
            alive[i], gone[i] = 0, 1
    while (gone == 1).any():  # one blast can set off the next
        i = np.argmax(gone == 1)
        gone[i] = 2
        for j in range(TANKS):
            if alive[j] and np.hypot(tank[i, 0] - tank[j, 0], tank[i, 1] - tank[j, 1]) < BLAST and sees(v, h, tank[i, 0], tank[i, 1], tank[j, 0], tank[j, 1]):
                alive[j], gone[j], killer[j] = 0, 1, killer[i] % TANKS + TANKS * BLOWN


# ---- what a driver sees, always from its own seat: forward is +x

@njit(cache=True)
def ray(v, h, x, y, dx, dy, far):
    """Distance to the first wall."""
    cx, cy = int(x), int(y)
    tx = ((cx + 1 - x) if dx > 0 else (x - cx)) / max(abs(dx), 1e-9)
    ty = ((cy + 1 - y) if dy > 0 else (y - cy)) / max(abs(dy), 1e-9)
    sx, sy = 1 / max(abs(dx), 1e-9), 1 / max(abs(dy), 1e-9)
    while True:
        if tx < ty:
            if tx > far or not (0 <= cy < H) or v[cy, cx + (dx > 0)]:
                return min(tx, far)
            cx += 1 if dx > 0 else -1
            tx += sx
        else:
            if ty > far or not (0 <= cx < W) or h[cy + (dy > 0), cx]:
                return min(ty, far)
            cy += 1 if dy > 0 else -1
            ty += sy


@njit(cache=True)
def sees(v, h, ax, ay, bx, by):
    d = np.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
    return d < 1e-6 or ray(v, h, ax, ay, (bx - ax) / d, (by - ay) / d, d) >= d - 1e-9


@njit(cache=True)
def refuge(dist, tank, alive, i):
    """The cell farthest from every enemy that tank i can reach before any of them."""
    here = cell_of(tank[i, 0], tank[i, 1])
    best, spot = -99.0, here
    for c in range(CELLS):
        close = 99
        for j in range(TANKS):
            if j != i and alive[j]:
                close = min(close, dist[c, cell_of(tank[j, 0], tank[j, 1])])
        if dist[here, c] < min(close, 9) and min(close, 10) - 0.7 * dist[here, c] > best:
            best, spot = min(close, 10) - 0.7 * dist[here, c], c
    return spot


@njit(cache=True)
def ring(dist, tank, alive, i, j):
    """Where tank i goes to snipe at tank j: some way off, ahead rather than behind, and not next to anybody else."""
    here, best = cell_of(tank[i, 0], tank[i, 1]), 1e9
    spot = here
    for c in range(CELLS):
        x, y = c % W + 0.5, c // W + 0.5
        dx, dy = x - tank[i, 0], y - tank[i, 1]
        far = np.hypot(dx, dy)
        if far < 0.8 or dist[here, c] > 90:  # never where it already is: whoever stands still gets hit
            continue
        bad = 2 * abs(np.hypot(x - tank[j, 0], y - tank[j, 1]) - RING) + 0.5 * far + 0.7 * (1 - (dx * np.cos(tank[i, 2]) + dy * np.sin(tank[i, 2])) / far)
        for k in range(TANKS):
            if k != i and alive[k] and np.hypot(x - tank[k, 0], y - tank[k, 1]) < RING - 1:
                bad += 5
        if bad < best:
            best, spot = bad, c
    return spot


@njit(cache=True)
def goal_cell(dist, tank, alive, goal, i):
    """Where the order sends tank i, or -1 when the order no longer makes sense."""
    order, foe = goal[i]
    if order == HIDE:
        return refuge(dist, tank, alive, i)
    if foe == i or not alive[foe]:
        return -1
    return ring(dist, tank, alive, i, foe) if order == SNIPE else cell_of(tank[foe, 0], tank[foe, 1])


@njit(cache=True)
def glide(v, h, x, y, vx, vy):
    """The next straight piece of a shell's flight: (x, y, vx, vy, ticks). Following it with fly() is just as exact, but slow."""
    gap, sx, sy, n = HALF_WALL + SHELL_R, abs(vx) + 1e-12, abs(vy) + 1e-12, 0.0
    cx, cy = int(x), int(y)
    fx, fy = x - cx, y - cy
    out_x, out_y = (1 - gap - fx if vx > 0 else fx - gap) / sx, (1 - gap - fy if vy > 0 else fy - gap) / sy
    if gap < fy < 1 - gap:  # in the open middle of a row: on to the first wall across it, or until it leaves the middle
        g = cx + (vx > 0)
        while not v[cy, g]:
            g += 1 if vx > 0 else -1
        wall = (abs(g - x) - gap) / sx
        if wall < 1 <= out_y:  # a bounce is the same line from the mirror image of where it is now
            return 2 * (g - gap if vx > 0 else g + gap) - x, y, -vx, vy, 1
        n = min(wall, out_y)
    if gap < fx < 1 - gap:  # the same for columns
        g = cy + (vy > 0)
        while not h[g, cx]:
            g += 1 if vy > 0 else -1
        wall = (abs(g - y) - gap) / sy
        if wall < 1 <= out_x:
            return x, 2 * (g - gap if vy > 0 else g + gap) - y, vx, -vy, 1
        n = max(n, min(wall, out_x))
    if n < 1:  # round a corner: one exact tick, written as a straight one that ends in the same place
        x, y, vx, vy = fly(v, h, x, y, vx, vy)
        return x - vx, y - vy, vx, vy, 1
    return x, y, vx, vy, int(n)


@njit(cache=True)
def meet(dx, dy, vx, vy, c, s, n):
    """The first of the next n ticks in which a shell touches a tank, or 0. The shell is seen from the tank's middle."""
    first, last = 1.0, float(n)
    for d, w in ((dx, vx), (dy, vy)):
        w = w if abs(w) > 1e-9 else 1e-9
        p, q = (-REACH - d) / w, (REACH - d) / w
        first, last = max(first, min(p, q)), min(last, max(p, q))
    for k in range(int(np.ceil(first)), int(np.floor(last)) + 1):
        if hull(dx + k * vx, dy + k * vy, c, s) < SHELL_R:
            return k
    return 0


@njit(cache=True)
def foretell(v, h, tank, cs, sn, alive, move, i, a, speed, steps, hold, out):
    """Fly a shot from tank i ahead. out = (hits an enemy where it stands, hits one that keeps driving as it does, comes back
    on tank i), each 0 for no and otherwise larger the sooner. Returns the tank it hits where it stands.
    A laser burns its whole line at once, in hold ticks. For everything else hold is 0."""
    x, y, vx, vy = tank[i, 0] + np.cos(a) * MUZZLE, tank[i, 1] + np.sin(a) * MUZZLE, np.cos(a) * speed, np.sin(a) * speed
    t, who = 0, -1
    if solid(v, h, x, y, SHELL_R - 1e-9):  # no room to turn the gun that way
        out[1], out[2] = 0, 1
        return who
    while t < steps and (who < 0 or out[1] == 0):
        x, y, vx, vy, n = glide(v, h, x, y, vx, vy)
        n = min(n, steps - t, HZ - t if t < HZ else steps)
        lead, led = (hold, 0) if hold else (t, 1) if t < HZ else (HZ, 0)
        hit, ahead = n + 1, n + 1
        for j in range(TANKS):
            if not alive[j]:
                continue
            dx, dy = x - tank[j, 0], y - tank[j, 1]
            if who < 0:
                k = meet(dx, dy, vx, vy, cs[j], sn[j], n)
                if 0 < k < hit:
                    hit, first = k, j
            if out[1] == 0 and j != i:
                k = meet(dx - move[j, 0] * lead, dy - move[j, 1] * lead, vx - move[j, 0] * led, vy - move[j, 1] * led, cs[j], sn[j], n)
                if 0 < k < ahead:
                    ahead = k
        back = hit <= n and first == i
        if ahead <= n and not (back and hit < ahead):
            out[1] = 1 - 0.7 * (t + ahead) / steps
        if back:
            out[2] = 1 - 0.7 * (t + hit) / steps
            break
        if hit <= n:
            out[0], who = 1 - 0.7 * (t + hit) / steps, first
        x, y, t = x + n * vx, y + n * vy, t + n
    return who


@njit(cache=True)
def roll(v, h, x, y, a, c, s, go, turn):
    """Two ticks of holding the keys, with the same wall rules as tick(). Two at a time is fine: nothing covers half a hull in that.
    c and s are the cosine and sine of a, handed along because working them out is what takes the time."""
    if turn:
        na = a + 2 * (TURN if turn == 2 else -TURN)
        nc, ns = np.cos(na), np.sin(na)
        if not blocked(v, h, x, y, nc, ns):
            a, c, s = na, nc, ns
    if go:
        d = 2 * (FORWARD if go == 1 else -BACK)
        if not blocked(v, h, x + c * d, y + s * d, c, s):
            x, y = x + c * d, y + s * d
    return x, y, a, c, s


@njit(cache=True)
def futures(v, h, tank, i, hold, out):
    """The nine lines dodge() weighs: out[way] = where tank i would be every other tick. Only for showing them on the page."""
    for m in range(9):
        x, y, a = tank[i]
        c, s = np.cos(a), np.sin(a)
        for t in range(DODGE // 2 + 1):
            out[m, t, 0], out[m, t, 1] = x, y
            x, y, a, c, s = roll(v, h, x, y, a, c, s, m // 3, m % 3 if 2 * t >= hold else 0)


@njit(cache=True)
def dodge(v, h, tank, i, path, danger, count, kind, beam, hold, out):
    """For each way of holding the keys, the tick in which something hits tank i, or FORESEE when nothing does.
    hold[j]: ticks until the laser of tank j burns the line beam[j], in which it cannot turn. 0 for everybody else."""
    for m in range(9):
        x, y, a = tank[i]
        c, s = np.cos(a), np.sin(a)
        out[m] = FORESEE
        for t in range(1, FORESEE, 2):
            x, y, a, c, s = roll(v, h, x, y, a, c, s, m // 3, m % 3 if t > hold[i] else 0)
            hit = False
            for q in range(count):
                n = danger[q]
                dx, dy = path[n, t, 0] - x, path[n, t, 1] - y
                hit = hit or (abs(dx) < 0.4 and abs(dy) < 0.4 and hull(dx, dy, c, s) < RADIUS[kind[n]] + 0.02)
            for j in range(TANKS):
                if t - 1 < hold[j] <= t + 1:
                    for p in range(10 if j == i else 0, LASER_STEPS):  # its own beam only once it comes back
                        dx, dy = beam[j, p, 0] - x, beam[j, p, 1] - y
                        hit = hit or (abs(dx) < 0.4 and abs(dy) < 0.4 and hull(dx, dy, c, s) < SHELL_R + 0.02)
            if hit:
                out[m] = t
                break


@njit(cache=True)
def charged(power, burst, gun, i):
    """How far tank i's own weapon is charged. The page shows it as the bar above the tank."""
    return 1.0 if power[i] or burst[i] else 1 - gun[i, 2] / CHARGE[gun[i, 1]]


@njit(cache=True)
def observe(v, h, nxt, dist, tank, alive, power, burst, wait, move, shell, own, kind, goal, gun, out):
    out[:] = 0
    # Fly everything ahead once, noting how close it will come to each tank and when.
    path = np.full((SLOTS, FORESEE, 2), -9.0)
    near = np.full((SLOTS, TANKS), 9.0)
    when = np.zeros((SLOTS, TANKS))
    after = np.full(SLOTS, -1)
    cs, sn = np.cos(tank[:, 2]), np.sin(tank[:, 2])
    for n in range(SLOTS):
        if shell[n, 4] <= 0:
            continue
        x, y, vx, vy, life, _ = shell[n]
        fresh = kind[n] != SHARD and life > (BULLET_LIFE if kind[n] == GATLING else SHELL_LIFE) - REACT
        for t in range(int(min(FORESEE, life))):
            if kind[n] == HOMING and life - t < HOMING_LIFE - HOMING_AFTER:
                vx, vy, after[n] = steer(nxt, dist, tank, alive, x, y, vx, vy)
            x, y, vx, vy = fly(v, h, x, y, vx, vy)
            path[n, t, 0], path[n, t, 1] = x, y
            for j in range(TANKS):
                dx, dy = x - tank[j, 0], y - tank[j, 1]
                if alive[j] and abs(dx) < 3.5 and abs(dy) < 3.5 and (own[n] == j or not fresh):
                    d = hull(dx, dy, cs[j], sn[j])
                    if d < near[n, j] - 1e-6:
                        near[n, j], when[n, j] = d, t

    hold, beam = np.zeros(TANKS, np.int64), np.empty((TANKS, LASER_STEPS, 2))
    for i in range(TANKS):
        if alive[i] and power[i] == LASER and burst[i]:
            hold[i] = burst[i]
            x, y, vx, vy = tank[i, 0] + cs[i] * MUZZLE, tank[i, 1] + sn[i] * MUZZLE, cs[i] * SHELL_V, sn[i] * SHELL_V
            for t in range(LASER_STEPS):
                x, y, vx, vy = fly(v, h, x, y, vx, vy)
                beam[i, t, 0], beam[i, t, 1] = x, y

    # Every gun first: who is loaded, and where would a shot go right now or after a few ticks of turning?
    left, bomb, spot = np.zeros(TANKS, np.int64), np.full(TANKS, -1), np.empty(3)
    turned = np.full((TANKS, TANKS), AIMS)  # turned[i, j]: ticks tank i has to turn until its gun points at tank j
    for i in range(TANKS):
        if not alive[i]:
            continue
        left[i], bomb[i] = shots(gun, shell, own, kind, i)
        if power[i] or burst[i] or left[i] <= QUICK:
            speed, steps, lit = SHELL_V, 75, 0
            if power[i] == LASER:
                steps, lit = LASER_STEPS, hold[i] if hold[i] else SPIN
            elif power[i] == GATLING or burst[i]:
                speed, steps = BULLET_V, 60
            for r in range(AIMS):
                k = AT_AIM + 3 * r
                hit = foretell(v, h, tank, cs, sn, alive, move, i, tank[i, 2] + (r - AIMS // 2) * TURN, speed, steps, lit, out[i, k:k + 3])
                if hit >= 0 and (hold[i] == 0 or r == AIMS // 2):
                    turned[i, hit] = min(turned[i, hit], abs(r - AIMS // 2))
            # All the way round: where would a shot reach somebody, off the walls if need be? Three directions per slice, and
            # not far ahead: nobody stands still for long.
            steps = steps if power[i] == LASER else 45
            close = False
            for j in range(TANKS):
                close = close or (j != i and alive[j] and np.hypot(tank[j, 0] - tank[i, 0], tank[j, 1] - tank[i, 1]) < MUZZLE + steps * speed + REACH)
            for r in range(3 * RAYS if close else 0):
                k = AT_BANK + (r + 1) // 3 % RAYS
                spot[0], spot[1], spot[2] = 0, 1, 0  # only where they stand
                foretell(v, h, tank, cs, sn, alive, move, i, tank[i, 2] + r * 2 * np.pi / (3 * RAYS), speed, steps, lit, spot)
                out[i, k] = max(out[i, k], spot[0])

    danger, until = np.empty(SLOTS, np.int64), np.empty(9)
    for i in range(TANKS):
        if not alive[i]:
            continue
        o = out[i]
        x, y, a = tank[i]
        c, s = cs[i], sn[i]
        here = cell_of(x, y)
        for r in range(RAYS):
            b = a + r * 2 * np.pi / RAYS
            o[r] = ray(v, h, x, y, np.cos(b), np.sin(b), 3.0) / 3
        o[AT_BLOCK] = tank_blocked(v, h, x + c * FORWARD, y + s * FORWARD, a)
        o[AT_BLOCK + 1] = tank_blocked(v, h, x - c * BACK, y - s * BACK, a)
        o[AT_BLOCK + 2] = tank_blocked(v, h, x, y, a - TURN)
        o[AT_BLOCK + 3] = tank_blocked(v, h, x, y, a + TURN)

        o[AT_GUN] = left[i] == 0
        o[CAN_FIRE] = wait[i] == 0 and burst[i] == 0 and (bomb[i] >= 0 or goal[i, 0] != HIDE and (left[i] == 0 or power[i] != NONE))  # only its commander gives leave to fire
        if power[i]:
            o[CAN_FIRE + power[i]] = 1
        o[AT_GUN + 6] = burst[i] > 0
        o[AT_GUN + 7] = min(1, left[i] / QUICK)
        if bomb[i] >= 0:
            bx, by = shell[bomb[i], 0], shell[bomb[i], 1]
            o[AT_FUSE] = 1
            for j in range(TANKS):
                d = np.sqrt((bx - tank[j, 0]) ** 2 + (by - tank[j, 1]) ** 2)
                if alive[j] and d < 3 and sees(v, h, bx, by, tank[j, 0], tank[j, 1]):
                    k = AT_FUSE + (2 if j == i else 1)
                    o[k] = max(o[k], 1 - d / 3)

        o[AT_ORDER + goal[i, 0]] = 1
        target = goal_cell(dist, tank, alive, goal, i)
        if target >= 0:
            # Aim for the cell after next when it is in view, so routes cut corners instead of zigzagging.
            w = nxt[here, target]
            w2 = nxt[w, target]
            if sees(v, h, x, y, w2 % W + 0.5, w2 // W + 0.5):
                w = w2
            dx, dy = w % W + 0.5 - x, w // W + 0.5 - y
            o[AT_WAY], o[AT_WAY + 1], o[AT_WAY + 2] = dx * c + dy * s, -dx * s + dy * c, dist[here, target] / 10

        # Enemies: the ordered target first, then the closest.
        order = np.full(TANKS, 1e9)
        for j in range(TANKS):
            if j != i and alive[j]:
                order[j] = way(dist, x, y, tank[j, 0], tank[j, 1])
                if goal[i, 0] != HIDE and goal[i, 1] == j:
                    order[j] = -1
        for q in range(TANKS - 1):
            j, k = np.argmin(order), AT_FOES + FOE * q
            if order[j] > 1e8:
                break
            dx, dy, da = tank[j, 0] - x, tank[j, 1] - y, tank[j, 2] - a
            o[k], o[k + 1], o[k + 2] = 1, (dx * c + dy * s) / 4, (-dx * s + dy * c) / 4
            o[k + 3], o[k + 4] = np.cos(da), np.sin(da)
            o[k + 5], o[k + 6] = (move[j, 0] * c + move[j, 1] * s) / FORWARD, (-move[j, 0] * s + move[j, 1] * c) / FORWARD
            o[k + 7] = dist[here, cell_of(tank[j, 0], tank[j, 1])] / 10
            o[k + 8] = sees(v, h, x, y, tank[j, 0], tank[j, 1])
            o[k + 9], o[k + 10] = left[j] == 0, min(1, left[j] / QUICK)
            if power[j] or burst[j]:
                o[k + 10 + (power[j] if power[j] else GATLING)] = 1
            o[k + 15], o[k + 16] = max(0, 1 - turned[j, i] / (AIMS // 2 + 1)), charged(power, burst, gun, j)
            order[j] = 1e9

        # What is flying: whatever comes closest soonest. A bomb counts from farther off, for it can burst at any moment.
        score = np.where(near[:, i] > 2, 9.0, near[:, i]) + when[:, i] * 0.01
        count = 0
        for n in range(SLOTS):
            if near[n, i] < 3.3:  # as far as it can drive in the time it sees ahead
                danger[count] = n
                count += 1
            if kind[n] == BOMB:
                score[n] -= 1
        for q in range(NEAR_SHELLS):
            n, k = np.argmin(score), AT_THREATS + THREAT * q
            if near[n, i] > 2 or score[n] > 1e8:
                break
            dx, dy, vx, vy = shell[n, 0] - x, shell[n, 1] - y, shell[n, 2] / SHELL_V, shell[n, 3] / SHELL_V
            o[k], o[k + 1], o[k + 2] = 1, dx * c + dy * s, -dx * s + dy * c
            o[k + 3], o[k + 4] = vx * c + vy * s, -vx * s + vy * c
            o[k + 5], o[k + 6] = 1 - when[n, i] / HZ, 1 - near[n, i] / 2
            o[k + 7], o[k + 8] = after[n] == i, kind[n] == BOMB
            score[n] = 1e9
        if count or hold.any():
            dodge(v, h, tank, i, path, danger, count, kind, beam, hold, until)
        else:
            until[:] = FORESEE
        for m in range(9):  # how long each way of holding the keys goes well: in the time it has to act on right away, and after that
            o[AT_DODGE + m], o[AT_LATER + m] = min(1, until[m] / DODGE), min(1, max(0, until[m] - DODGE) / (FORESEE - 1 - DODGE))

        # Its own weapon, even while that is still charging, and how close it is to a tank that may blow up
        o[AT_ARMS + gun[i, 1] - LASER], o[AT_ARMS + 4] = 1, charged(power, burst, gun, i)
        for j in range(TANKS):
            if j != i and alive[j]:
                o[AT_ARMS + 5] = max(o[AT_ARMS + 5], 1 - np.hypot(tank[j, 0] - x, tank[j, 1] - y) / (2 * BLAST))

        # A missile that is after tank i, or will be once it wakes up. Better to have somebody else nearer by then.
        for n in range(SLOTS):
            if shell[n, 4] > 0 and kind[n] == HOMING:
                far = dist[cell_of(shell[n, 0], shell[n, 1]), here]
                nearest = True
                for j in range(TANKS):
                    nearest = nearest and not (j != i and alive[j] and dist[cell_of(shell[n, 0], shell[n, 1]), cell_of(tank[j, 0], tank[j, 1])] < far)
                if nearest and 1 - far / 20 > o[AT_HUNT]:
                    o[AT_HUNT] = 1 - far / 20
                    o[AT_HUNT + 1] = max(0, shell[n, 4] - HOMING_LIFE + HOMING_AFTER) / HOMING_AFTER
                    o[AT_HUNT + 2] = own[n] == i
        o[AT_HABIT], o[AT_HABIT + 1] = move[i, 2], move[i, 3]


# ---- tactics

# A tactic is a list of rules: two conditions and an order. The first one counts whose conditions both hold. A coach writes up to six.
# The line after them says what happens when none fits: rush the closest enemy.
RULES, LATE = 7, 3  # LATE: decisions until the answer to a question is there, as measured in the game
ALWAYS, EMPTY, LOADED, FOE_NEAR, FOE_FAR, FOE_EMPTY, FOE_LOADED, ONE_LEFT, MANY_LEFT, HAS_LASER, HAS_GATLING, HAS_MISSILE, HAS_BOMB = range(13)
REST = [ALWAYS, ALWAYS, RUSH]


@njit(cache=True)
def facts(dist, tank, alive, power, gun, i, true):
    """Notes which conditions hold for tank i. Returns the closest enemy, or -1."""
    foe, near, left = -1, 1e9, 0
    for j in range(TANKS):
        if j != i and alive[j]:
            left += 1
            away = way(dist, tank[i, 0], tank[i, 1], tank[j, 0], tank[j, 1])
            if away < near:
                foe, near = j, away
    true[ALWAYS], true[LOADED], true[EMPTY] = True, power[i] != NONE, power[i] == NONE
    true[FOE_NEAR], true[FOE_FAR] = near < 3.5, near >= 3.5
    true[FOE_LOADED] = foe >= 0 and power[foe] != NONE
    true[FOE_EMPTY], true[ONE_LEFT], true[MANY_LEFT] = not true[FOE_LOADED], left == 1, left >= 3
    for k in range(4):
        true[HAS_LASER + k] = gun[i, 1] == LASER + k
    return foe


@njit(cache=True)
def command(dist, tank, alive, power, gun, tactic, finds, i, goal):
    """The order that tank i's commander gives now. Returns which rule of its coach counts, and that is not always the one it picks:
    finds[r] says how likely it is to pick each of them while r counts, added up from the first."""
    true = np.zeros(HAS_BOMB + 1, np.bool_)
    foe, rule, pick, roll = facts(dist, tank, alive, power, gun, i, true), 0, 0, np.random.random()
    while rule < RULES - 1 and not (true[tactic[rule, 0]] and true[tactic[rule, 1]]):
        rule += 1
    while pick < RULES - 1 and roll >= finds[rule, pick]:
        pick += 1
    order = tactic[pick, 2] if foe >= 0 else HIDE
    goal[i, 0], goal[i, 1] = order, 0 if order == HIDE else foe
    return rule


# ---- rewards, for training only

@njit(cache=True)
def progress(dist, tank, alive, goal, i):
    """How well tank i's place fits its order. A driver is paid for what changes, and nothing is to be had from driving in circles."""
    here, (order, foe) = cell_of(tank[i, 0], tank[i, 1]), goal[i]
    if order == HIDE:
        close = 6
        for j in range(TANKS):
            if j != i and alive[j]:
                close = min(close, dist[here, cell_of(tank[j, 0], tank[j, 1])])
        return 0.12 * close
    if foe == i or not alive[foe]:
        return 0.0
    if order == SNIPE:  # not how far it is to the cell it is sent to: that one moves on as soon as it gets there
        return -0.12 * min(6, abs(np.hypot(tank[i, 0] - tank[foe, 0], tank[i, 1] - tank[foe, 1]) - RING))
    # Two cells is close enough to an enemy. Rewarded all the way, drivers ram each other and fire at contact.
    return -0.12 * max(2, min(12, dist[here, cell_of(tank[foe, 0], tank[foe, 1])]))


@njit(parallel=True, cache=True)
def advance(v, h, nxt, dist, tank, alive, power, burst, wait, stuck, move, shell, own, kind, clock, gun, goal, patience,
            answer, tactic, finds, rule, used, keys, obs, reward, done, tally):
    """One decision for every game: hold the keys for STEP ticks, score it, start new games where needed.
    obs comes in as what they saw when they chose these keys, and goes out as what they see next."""
    for e in prange(len(tank)):
        was = alive[e].copy()
        before = np.zeros(TANKS)
        reward[e] = 0
        done[e] = 0
        for i in range(TANKS):
            if was[i]:
                before[i] = progress(dist[e], tank[e], alive[e], goal[e], i)
                go, side = lean(keys[e], i)  # jerking back and forth costs a little, or it drives like no human would
                reward[e, i] -= 0.01 * (max(0.0, -go * move[e, i, 2]) + max(0.0, -side * move[e, i, 3]))
                if keys[e, i, 2] and wait[e, i] == 0 and power[e, i] == NONE:
                    reward[e, i] -= 0.01  # a shell in the air is a danger to everyone, its owner included
                ways = obs[e, i, AT_DODGE:AT_DODGE + 9]  # driving into a shot that another way would have got around. A hit alone teaches that too slowly
                reward[e, i] -= 0.1 * (ways.max() - ways[3 * keys[e, i, 0] + (keys[e, i, 1] if keys[e, i, 1] < 3 else 0)])
        got = np.zeros(TANKS, np.int64)
        beam, beam_n = np.empty((TANKS, 12, 2)), np.zeros(TANKS, np.int64)
        killer = np.full(TANKS, -1, np.int64)
        for _ in range(STEP):
            tick(v[e], h[e], nxt[e], dist[e], tank[e], alive[e], power[e], burst[e], wait[e], stuck[e], move[e], shell[e], own[e], kind[e],
                 clock[e], gun[e], goal[e], keys[e], killer, got, beam, beam_n)
        for i in range(TANKS):
            if not was[i]:
                continue
            used[e, i, rule[e, i, 0], 0] += 1
            if stuck[e, i]:
                reward[e, i] -= 0.01
            if np.hypot(move[e, i, 0], move[e, i, 1]) < FORWARD / 4:
                reward[e, i] -= 0.015  # or two tanks sit waiting for each other to come round the corner
            if alive[e, i]:
                if goal_cell(dist[e], tank[e], alive[e], goal[e], i) >= 0:
                    reward[e, i] += progress(dist[e], tank[e], alive[e], goal[e], i) - before[i]
            else:
                done[e, i] = 1
                k, what, bounces = killer[i] % TANKS, killer[i] // TANKS % KINDS, killer[i] // TANKS // KINDS
                reward[e, i] -= 2.5 if k == i else 2.0 if goal[e, i, 0] == HIDE else 1.5
                tally[e, i, 1] += 1
                used[e, i, rule[e, i, 0], 2] += 1
                if k == i:
                    tally[e, i, 2] += 1
                    tally[e, i, 6 + KINDS + what] += 1
                else:
                    # Long shots and shots off a wall or two pay more: they are worth watching. More bounces than that are luck.
                    trick = bounces if bounces < 3 and what in (NONE, LASER, GATLING, BOMB) else 0
                    far = np.hypot(tank[e, k, 0] - tank[e, i, 0], tank[e, k, 1] - tank[e, i, 1])
                    reward[e, k] += (min(1.5, max(0.2, far - 0.5)) + 0.3 * trick) * (1.5 if goal[e, k, 0] != HIDE and goal[e, k, 1] == i else 1.0)
                    tally[e, k, 0] += 1
                    tally[e, k, 6 + what] += 1
                    tally[e, k, 6 + 2 * KINDS] += trick > 0
                    tally[e, k, 7 + 2 * KINDS] += far
                    tally[e, k, 8 + 2 * KINDS] += far < 2
                    used[e, k, rule[e, k, 0], 1] += 1
        left = alive[e].sum()
        if left <= 1 and clock[e, 1] == 0:
            clock[e, 1] = clock[e, 0] + AFTER
        if left == 0 or clock[e, 0] >= ROUND or 0 < clock[e, 1] <= clock[e, 0]:
            for i in range(TANKS):
                if alive[e, i]:
                    done[e, i] = 1
                    reward[e, i] += 1.5 if left == 1 else -0.5
                    tally[e, i, 3] += left == 1
            tally[e, 0, 4] += 1
            tally[e, 0, 5] += clock[e, 0]
            reset(v[e], h[e], nxt[e], dist[e], tank[e], alive[e], power[e], burst[e], wait[e], stuck[e], move[e], shell[e], clock[e], gun[e], np.random.randint(3))
            patience[e] = -1
        for i in range(TANKS):
            if not alive[e, i]:
                continue
            if patience[e, i] < 0:  # a new round: its commander had the break to think
                rule[e, i, 0] = command(dist[e], tank[e], alive[e], power[e], gun[e], tactic[e, i], finds[e, i], i, goal[e])
                patience[e, i] = np.random.randint(LATE + 1, 25)
            patience[e, i] -= 1
            if patience[e, i] == LATE:
                rule[e, i, 1] = command(dist[e], tank[e], alive[e], power[e], gun[e], tactic[e, i], finds[e, i], i, answer[e])
            elif patience[e, i] <= 0:
                goal[e, i], rule[e, i, 0], patience[e, i] = answer[e, i], rule[e, i, 1], np.random.randint(16, 30)
            if goal_cell(dist[e], tank[e], alive[e], goal[e], i) < 0:  # it has come to nothing: the closest enemy, as in the game
                goal[e, i, 0], goal[e, i, 1] = HIDE, 0
                for j in range(TANKS):
                    if j != i and alive[e, j] and (goal[e, i, 0] == HIDE or way(dist[e], tank[e, i, 0], tank[e, i, 1], tank[e, j, 0], tank[e, j, 1])
                                                   < way(dist[e], tank[e, i, 0], tank[e, i, 1], tank[e, goal[e, i, 1], 0], tank[e, goal[e, i, 1], 1])):
                        goal[e, i, 0], goal[e, i, 1] = RUSH, j
        observe(v[e], h[e], nxt[e], dist[e], tank[e], alive[e], power[e], burst[e], wait[e], move[e], shell[e], own[e], kind[e],
                goal[e], gun[e], obs[e])


class Arena:
    def __init__(self, games=1):
        n = games
        self.v, self.h = np.zeros((n, H, W + 1), np.uint8), np.zeros((n, H + 1, W), np.uint8)
        self.nxt, self.dist = np.zeros((n, CELLS, CELLS), np.int64), np.zeros((n, CELLS, CELLS), np.int64)
        self.tank, self.alive = np.zeros((n, TANKS, 3)), np.zeros((n, TANKS), np.uint8)
        self.power, self.burst = np.zeros((n, TANKS), np.int64), np.zeros((n, TANKS), np.int64)
        self.wait, self.stuck = np.zeros((n, TANKS), np.int64), np.zeros((n, TANKS), np.uint8)
        self.shell = np.zeros((n, SLOTS, 6))
        self.own, self.kind = np.zeros((n, SLOTS), np.int64), np.zeros((n, SLOTS), np.int64)
        self.move = np.zeros((n, TANKS, 4))  # smoothed speed, for leading a shot, and which way its last keys leaned
        self.clock = np.zeros((n, 2), np.int64)  # time, and when a won round ends
        self.gun = np.zeros((n, TANKS, 3), np.int64)  # ticks until it is loaded, the tank's own weapon, and ticks until that is ready
        self.goal, self.patience = np.zeros((n, TANKS, 2), np.int64), np.full((n, TANKS), -1)
        self.answer = np.zeros((n, TANKS, 2), np.int64)
        # Without a coach the orders are drawn at random, for a driver has to learn to follow any of them
        self.tactic = np.tile(np.array([[ALWAYS, ALWAYS, order] for order in range(3)] + [REST] * (RULES - 3)), (n, TANKS, 1, 1))
        self.finds = np.tile(np.minimum(1, np.arange(1, RULES + 1) / 3), (n, TANKS, RULES, 1))
        self.rule = np.zeros((n, TANKS, 2), np.int64)  # which one counts: for the order in force, and for the one on its way
        self.used = np.zeros((n, TANKS, RULES, 3))  # by rule: decisions while it was in force, and kills and deaths meanwhile
        self.obs = np.zeros((n, TANKS, OBS), np.float32)
        self.reward, self.done = np.zeros((n, TANKS), np.float32), np.zeros((n, TANKS), np.uint8)
        # kills, deaths, own goals, wins, rounds and their ticks (seat 0), kills and own goals by weapon, kills off a wall, their distances added up, kills from under two cells
        self.tally = np.zeros((n, TANKS, 9 + 2 * KINDS))
        for e in range(n):
            self.reset(e)

    def reset(self, e=0, field=None):
        reset(self.v[e], self.h[e], self.nxt[e], self.dist[e], self.tank[e], self.alive[e], self.power[e], self.burst[e],
              self.wait[e], self.stuck[e], self.move[e], self.shell[e], self.clock[e], self.gun[e], np.random.randint(3) if field is None else field)

    def advance(self, keys):
        """Training step for all games at once."""
        advance(self.v, self.h, self.nxt, self.dist, self.tank, self.alive, self.power, self.burst, self.wait, self.stuck,
                self.move, self.shell, self.own, self.kind, self.clock, self.gun, self.goal, self.patience, self.answer, self.tactic, self.finds, self.rule,
                self.used, keys, self.obs, self.reward,
                self.done, self.tally)

    def tick(self, keys, e=0):
        """One tick of a live game. Returns who got hit by whom (see tick), what was picked up, and any laser beams."""
        killer, got = np.full(TANKS, -1, np.int64), np.zeros(TANKS, np.int64)
        beam, beam_n = np.empty((TANKS, 12, 2)), np.zeros(TANKS, np.int64)
        tick(self.v[e], self.h[e], self.nxt[e], self.dist[e], self.tank[e], self.alive[e], self.power[e], self.burst[e],
             self.wait[e], self.stuck[e], self.move[e], self.shell[e], self.own[e], self.kind[e], self.clock[e], self.gun[e], self.goal[e], keys,
             killer, got, beam, beam_n)
        return killer, got, [beam[i, :beam_n[i]] if beam_n[i] else None for i in range(TANKS)]

    def observe(self, e=0):
        observe(self.v[e], self.h[e], self.nxt[e], self.dist[e], self.tank[e], self.alive[e], self.power[e], self.burst[e],
                self.wait[e], self.move[e], self.shell[e], self.own[e], self.kind[e], self.goal[e], self.gun[e], self.obs[e])
        return self.obs[e]
