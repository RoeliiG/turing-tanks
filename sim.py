"""The rules of the arena, measured from AZ on y8.com. Training and the live game both run this file.

Units are maze cells, radians and ticks. One Arena holds many games side by side so training is fast;
the live server uses an Arena of one.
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
MUZZLE = TIP - SHELL_R - 0.005  # inside the barrel, so a shell can never start inside a wall
SHELL_V, SHELL_LIFE, MAX_SHELLS = 2.27 / HZ, 10 * HZ, 5
RELOAD = 6
SLOTS = 64  # shells per game

NONE, LASER, GATLING, HOMING = 0, 1, 2, 3
BURST, BULLET_V, BULLET_LIFE = 12, 3.2 / HZ, int(2.5 * HZ)
HOMING_LIFE, HOMING_TURN = 7 * HZ, np.radians(220) / HZ
LASER_STEPS = 160
ITEMS, ITEM_EVERY = 4, 4 * HZ
ROUND = 75 * HZ

ATTACK, GRAB, HIDE = 0, 1, 2
RAYS, NEAR_SHELLS, AIMS = 16, 5, 5
OBS = RAYS + 4 + 6 + 3 + 3 + 8 * (TANKS - 1) + 8 * NEAR_SHELLS + 3 * AIMS + 6
FORESEE = 36  # ticks of shell flight a driver sees ahead
AIM_STEPS = 75


# ---- walls. v[y, x] is the wall on grid line x beside row y; h[y, x] the wall on grid line y over column x.

@njit(cache=True)
def make_maze(v, h, nxt, dist):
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
    c, s = np.cos(a), np.sin(a)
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
def gap(tank, x, y):
    """Distance from a point to a tank's hull."""
    dx, dy = x - tank[0], y - tank[1]
    c, s = np.cos(tank[2]), np.sin(tank[2])
    a = max(abs(dx * c + dy * s) - BODY_L, 0.0)
    b = max(abs(-dx * s + dy * c) - BODY_W, 0.0)
    return np.sqrt(a * a + b * b)


@njit(cache=True)
def struck(tank, alive, x, y):
    for j in range(TANKS):
        if alive[j] and abs(tank[j, 0] - x) < 0.4 and abs(tank[j, 1] - y) < 0.4 and gap(tank[j], x, y) < SHELL_R:
            return j
    return -1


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
        j = struck(tank, alive, x, y)
        if j >= 0:
            path[n + 1, 0], path[n + 1, 1] = x, y
            return j, t, n + 2
    path[n + 1, 0], path[n + 1, 1] = x, y
    return -1, steps, n + 2


@njit(cache=True)
def cell_of(x, y):
    return min(H - 1, max(0, int(y))) * W + min(W - 1, max(0, int(x)))


@njit(cache=True)
def add_shell(shell, own, kind, tank, i, a, speed, life, k):
    for n in range(SLOTS):
        if shell[n, 4] <= 0:
            shell[n, 0], shell[n, 1] = tank[i, 0] + np.cos(a) * MUZZLE, tank[i, 1] + np.sin(a) * MUZZLE
            shell[n, 2], shell[n, 3], shell[n, 4] = np.cos(a) * speed, np.sin(a) * speed, life
            own[n], kind[n] = i, k
            return


@njit(cache=True)
def loaded(shell, own, kind, i):
    out = 0
    for n in range(SLOTS):
        if shell[n, 4] > 0 and own[n] == i and kind[n] == NONE:
            out += 1
    return MAX_SHELLS - out


# ---- one game

@njit(cache=True)
def reset(v, h, nxt, dist, tank, alive, power, burst, wait, stuck, shell, item, clock):
    make_maze(v, h, nxt, dist)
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
    shell[:, 4] = 0
    item[:] = 0
    clock[0] = 0


@njit(cache=True)
def tick(v, h, nxt, dist, tank, alive, power, burst, wait, stuck, shell, own, kind, item, clock, keys, killer, got, beam, beam_n):
    """keys[i] = (0 idle, 1 forward, 2 back), (0 straight, 1 left, 2 right), fire."""
    clock[0] += 1
    for i in range(TANKS):
        if not alive[i]:
            continue
        x, y, a = tank[i]
        stuck[i] = 0
        # Touching a wall cancels the whole move. Nothing slides: you have to turn away or back off.
        if keys[i, 1]:
            na = a + (TURN if keys[i, 1] == 2 else -TURN)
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
        for k in range(ITEMS):
            if item[k, 2] and power[i] == NONE and burst[i] == 0 and abs(item[k, 0] - tank[i, 0]) < 0.35 and abs(item[k, 1] - tank[i, 1]) < 0.35:
                power[i] = got[i] = int(item[k, 2])
                item[k, 2] = 0
        wait[i] = max(0, wait[i] - 1)

    fires = np.zeros(TANKS, np.uint8)  # settled first, so two lasers on one tick both count
    for i in range(TANKS):
        fires[i] = alive[i] and keys[i, 2] and wait[i] == 0 and burst[i] == 0 and (power[i] != NONE or loaded(shell, own, kind, i) > 0)
    for i in range(TANKS):
        a = tank[i, 2]
        if fires[i]:
            wait[i] = RELOAD
            if power[i] == LASER:
                hit, _, beam_n[i] = trace(v, h, tank, alive, i, a, SHELL_V, LASER_STEPS, beam[i])
                if hit >= 0:
                    killer[hit] = i
            elif power[i] == GATLING:
                burst[i] = BURST * 2
            elif power[i] == HOMING:
                add_shell(shell, own, kind, tank, i, a, SHELL_V, HOMING_LIFE, HOMING)
            else:
                add_shell(shell, own, kind, tank, i, a, SHELL_V, SHELL_LIFE, NONE)
            power[i] = NONE
        if burst[i] and alive[i]:
            burst[i] -= 1
            if burst[i] % 2 == 0:
                add_shell(shell, own, kind, tank, i, a + (np.random.random() - 0.5) * 0.2, BULLET_V, BULLET_LIFE, GATLING)

    for n in range(SLOTS):
        if shell[n, 4] <= 0:
            continue
        x, y, vx, vy, life = shell[n]
        if kind[n] == HOMING and life < HOMING_LIFE - HZ // 2:
            here, best, target = cell_of(x, y), 99, -1
            for j in range(TANKS):
                if alive[j] and j != own[n] and dist[here, cell_of(tank[j, 0], tank[j, 1])] < best:
                    best, target = dist[here, cell_of(tank[j, 0], tank[j, 1])], j
            if target >= 0:
                tx, ty = tank[target, 0], tank[target, 1]
                if best > 0:
                    c = nxt[here, cell_of(tx, ty)]
                    tx, ty = c % W + 0.5, c // W + 0.5
                turn = np.arctan2(ty - y, tx - x) - np.arctan2(vy, vx)
                turn = (turn + np.pi) % (2 * np.pi) - np.pi
                turn = min(HOMING_TURN, max(-HOMING_TURN, turn))
                c, s = np.cos(turn), np.sin(turn)
                vx, vy = vx * c - vy * s, vx * s + vy * c
        x, y, vx, vy = fly(v, h, x, y, vx, vy)
        shell[n, 0], shell[n, 1], shell[n, 2], shell[n, 3], shell[n, 4] = x, y, vx, vy, life - 1
        hit = struck(tank, alive, x, y)
        if hit >= 0 and killer[hit] < 0:
            killer[hit] = own[n]
            shell[n, 4] = 0
    for i in range(TANKS):
        if alive[i] and killer[i] >= 0:
            alive[i] = 0

    if clock[0] % ITEM_EVERY == 0:
        for k in range(ITEMS):
            if item[k, 2] == 0:
                x, y = np.random.randint(W) + 0.5, np.random.randint(H) + 0.5
                clear = True
                for j in range(TANKS):
                    clear = clear and not (alive[j] and abs(tank[j, 0] - x) < 1 and abs(tank[j, 1] - y) < 1)
                for j in range(ITEMS):
                    clear = clear and not (item[j, 2] and item[j, 0] == x and item[j, 1] == y)
                if clear:
                    item[k, 0], item[k, 1], item[k, 2] = x, y, np.random.randint(1, 4)
                break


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
def goal_cell(tank, alive, item, goal, i):
    """Where the order sends tank i, or -1 when the order no longer makes sense."""
    if goal[i, 0] == ATTACK and goal[i, 1] != i and alive[goal[i, 1]]:
        return cell_of(tank[goal[i, 1], 0], tank[goal[i, 1], 1])
    if goal[i, 0] == GRAB and item[goal[i, 1], 2]:
        return cell_of(item[goal[i, 1], 0], item[goal[i, 1], 1])
    return -1


@njit(cache=True)
def observe(v, h, nxt, dist, tank, alive, power, burst, wait, stuck, shell, own, kind, item, goal, out):
    out[:] = 0
    # Fly every shell ahead once, noting how close it will come to each tank and when.
    near = np.full((SLOTS, TANKS), 9.0)
    when = np.zeros((SLOTS, TANKS))
    for n in range(SLOTS):
        if shell[n, 4] <= 0:
            continue
        x, y, vx, vy = shell[n, 0], shell[n, 1], shell[n, 2], shell[n, 3]
        for t in range(int(min(FORESEE, shell[n, 4]))):
            for j in range(TANKS):
                if alive[j] and abs(tank[j, 0] - x) < 1.2 and abs(tank[j, 1] - y) < 1.2:
                    d = gap(tank[j], x, y)
                    if d < near[n, j] - 1e-6:
                        near[n, j], when[n, j] = d, t
            x, y, vx, vy = fly(v, h, x, y, vx, vy)

    path = np.empty((3, 2))
    for i in range(TANKS):
        if not alive[i]:
            continue
        o = out[i]
        x, y, a = tank[i]
        c, s = np.cos(a), np.sin(a)
        here = cell_of(x, y)
        k = 0
        for r in range(RAYS):
            b = a + r * 2 * np.pi / RAYS
            o[k] = ray(v, h, x, y, np.cos(b), np.sin(b), 3.0) / 3
            k += 1
        o[k] = tank_blocked(v, h, x + c * FORWARD, y + s * FORWARD, a)
        o[k + 1] = tank_blocked(v, h, x - c * BACK, y - s * BACK, a)
        o[k + 2] = tank_blocked(v, h, x, y, a - TURN)
        o[k + 3] = tank_blocked(v, h, x, y, a + TURN)
        k += 4
        ready = loaded(shell, own, kind, i)
        o[k] = ready / MAX_SHELLS
        o[k + 1] = wait[i] == 0 and burst[i] == 0 and (ready > 0 or power[i] != NONE)
        if power[i]:
            o[k + 1 + power[i]] = 1
        o[k + 5] = burst[i] > 0
        k += 6
        o[k + goal[i, 0]] = 1
        k += 3
        target = goal_cell(tank, alive, item, goal, i)
        if target >= 0:
            # Aim for the cell after next when it is in view, so routes cut corners instead of zigzagging.
            w = nxt[here, target]
            w2 = nxt[w, target]
            if sees(v, h, x, y, w2 % W + 0.5, w2 // W + 0.5):
                w = w2
            dx, dy = w % W + 0.5 - x, w // W + 0.5 - y
            o[k], o[k + 1], o[k + 2] = dx * c + dy * s, -dx * s + dy * c, dist[here, target] / 10
        k += 3

        # Enemies: the ordered target first, then the closest.
        order = np.full(TANKS, 1e9)
        for j in range(TANKS):
            if j != i and alive[j]:
                order[j] = dist[here, cell_of(tank[j, 0], tank[j, 1])] + 0.01 * j
                if goal[i, 0] == ATTACK and goal[i, 1] == j:
                    order[j] = -1
        for _ in range(TANKS - 1):
            j = np.argmin(order)
            if order[j] < 1e8:
                dx, dy, da = tank[j, 0] - x, tank[j, 1] - y, tank[j, 2] - a
                o[k], o[k + 1], o[k + 2] = 1, (dx * c + dy * s) / 4, (-dx * s + dy * c) / 4
                o[k + 3], o[k + 4] = np.cos(da), np.sin(da)
                o[k + 5] = dist[here, cell_of(tank[j, 0], tank[j, 1])] / 10
                o[k + 6] = sees(v, h, x, y, tank[j, 0], tank[j, 1])
                o[k + 7] = power[j] != NONE
                order[j] = 1e9
            k += 8

        # Shells: the ones that will come closest soonest.
        score = near[:, i] + when[:, i] * 0.01
        for _ in range(NEAR_SHELLS):
            n = np.argmin(score)
            if near[n, i] < 1.0 and score[n] < 1e8:
                dx, dy, vx, vy = shell[n, 0] - x, shell[n, 1] - y, shell[n, 2] / SHELL_V, shell[n, 3] / SHELL_V
                o[k], o[k + 1], o[k + 2] = 1, dx * c + dy * s, -dx * s + dy * c
                o[k + 3], o[k + 4] = vx * c + vy * s, -vx * s + vy * c
                o[k + 5], o[k + 6], o[k + 7] = 1 - when[n, i] / FORESEE, 1 - near[n, i], kind[n] == HOMING
                score[n] = 1e9
            k += 8

        # Where a shot would land now, and with the hull turned a little either way.
        for r in range(AIMS):
            hit, t, _ = trace(v, h, tank, alive, i, a + (r - AIMS // 2) * TURN * 1.5, SHELL_V, AIM_STEPS, path)
            if hit >= 0:
                o[k + (hit == i)] = 1
                o[k + 2] = 1 - t / AIM_STEPS
            k += 3

        best, m = 99, -1
        for n in range(ITEMS):
            if item[n, 2] and dist[here, cell_of(item[n, 0], item[n, 1])] < best:
                best, m = dist[here, cell_of(item[n, 0], item[n, 1])], n
        if m >= 0:
            dx, dy = item[m, 0] - x, item[m, 1] - y
            o[k], o[k + 1], o[k + 2] = (dx * c + dy * s) / 4, (-dx * s + dy * c) / 4, 1 - best / 10
            o[k + 2 + int(item[m, 2])] = 1


# ---- orders and rewards, for training only

@njit(cache=True)
def random_order(tank, alive, item, goal, patience, i):
    """Practise under every kind of order, held for as long as a language model takes to change its mind."""
    patience[i] = np.random.randint(8, 40)
    roll = np.random.random()
    if roll < 0.25:
        k = np.random.randint(ITEMS)
        if item[k, 2]:
            goal[i, 0], goal[i, 1] = GRAB, k
            return
    if roll > 0.85:
        goal[i, 0], goal[i, 1] = HIDE, 0
        return
    others = [j for j in range(TANKS) if j != i and alive[j]]
    if others:
        goal[i, 0], goal[i, 1] = ATTACK, others[np.random.randint(len(others))]


@njit(cache=True)
def progress(dist, tank, alive, item, goal, i):
    here = cell_of(tank[i, 0], tank[i, 1])
    if goal[i, 0] == HIDE:
        close = 6
        for j in range(TANKS):
            if j != i and alive[j]:
                close = min(close, dist[here, cell_of(tank[j, 0], tank[j, 1])])
        return 0.05 * close
    target = goal_cell(tank, alive, item, goal, i)
    return 0.0 if target < 0 else -0.05 * min(12, dist[here, target])


@njit(parallel=True, cache=True)
def advance(v, h, nxt, dist, tank, alive, power, burst, wait, stuck, shell, own, kind, item, clock, goal, patience,
            keys, obs, reward, done, tally):
    """One decision for every game: hold the keys for STEP ticks, score it, start new games where needed."""
    for e in prange(len(tank)):
        was = alive[e].copy()
        before = np.zeros(TANKS)
        for i in range(TANKS):
            if was[i]:
                before[i] = progress(dist[e], tank[e], alive[e], item[e], goal[e], i)
        reward[e] = 0
        done[e] = 0
        got = np.zeros(TANKS, np.int64)
        beam, beam_n = np.empty((TANKS, 12, 2)), np.zeros(TANKS, np.int64)
        killer = np.full(TANKS, -1, np.int64)
        for i in range(TANKS):
            if was[i] and keys[e, i, 2] and wait[e, i] == 0:
                reward[e, i] -= 0.01  # a shell in the air is a danger to everyone, its owner included
        for _ in range(STEP):
            tick(v[e], h[e], nxt[e], dist[e], tank[e], alive[e], power[e], burst[e], wait[e], stuck[e], shell[e], own[e], kind[e],
                 item[e], clock[e], keys[e], killer, got, beam, beam_n)
        for i in range(TANKS):
            if not was[i]:
                continue
            if stuck[e, i]:
                reward[e, i] -= 0.005
            if got[i]:
                reward[e, i] += 0.4 if goal[e, i, 0] == GRAB else 0.15
            if alive[e, i]:
                if not (goal[e, i, 0] != HIDE and goal_cell(tank[e], alive[e], item[e], goal[e], i) < 0):
                    reward[e, i] += progress(dist[e], tank[e], alive[e], item[e], goal[e], i) - before[i]
            else:
                done[e, i] = 1
                k = killer[i]
                reward[e, i] -= 1.5 if k == i or goal[e, i, 0] == HIDE else 1.0
                tally[e, i, 1] += 1
                if k == i:
                    tally[e, i, 2] += 1
                else:
                    reward[e, k] += 1.5 if goal[e, k, 0] == ATTACK and goal[e, k, 1] == i else 1.0
                    tally[e, k, 0] += 1
        left = alive[e].sum()
        if left <= 1 or clock[e, 0] >= ROUND:
            for i in range(TANKS):
                if alive[e, i]:
                    done[e, i] = 1
                    reward[e, i] += 0.5 if left == 1 else -0.5
                    tally[e, i, 3] += left == 1
            tally[e, 0, 4] += 1
            reset(v[e], h[e], nxt[e], dist[e], tank[e], alive[e], power[e], burst[e], wait[e], stuck[e], shell[e], item[e], clock[e])
            patience[e] = 0
        for i in range(TANKS):
            patience[e, i] -= 1
            if alive[e, i] and (patience[e, i] <= 0 or (goal[e, i, 0] != HIDE and goal_cell(tank[e], alive[e], item[e], goal[e], i) < 0)):
                random_order(tank[e], alive[e], item[e], goal[e], patience[e], i)
        observe(v[e], h[e], nxt[e], dist[e], tank[e], alive[e], power[e], burst[e], wait[e], stuck[e], shell[e], own[e], kind[e],
                item[e], goal[e], obs[e])


class Arena:
    def __init__(self, games=1):
        n = games
        self.v, self.h = np.zeros((n, H, W + 1), np.uint8), np.zeros((n, H + 1, W), np.uint8)
        self.nxt, self.dist = np.zeros((n, CELLS, CELLS), np.int64), np.zeros((n, CELLS, CELLS), np.int64)
        self.tank, self.alive = np.zeros((n, TANKS, 3)), np.zeros((n, TANKS), np.uint8)
        self.power, self.burst = np.zeros((n, TANKS), np.int64), np.zeros((n, TANKS), np.int64)
        self.wait, self.stuck = np.zeros((n, TANKS), np.int64), np.zeros((n, TANKS), np.uint8)
        self.shell = np.zeros((n, SLOTS, 5))
        self.own, self.kind = np.zeros((n, SLOTS), np.int64), np.zeros((n, SLOTS), np.int64)
        self.item, self.clock = np.zeros((n, ITEMS, 3)), np.zeros((n, 1), np.int64)
        self.goal, self.patience = np.zeros((n, TANKS, 2), np.int64), np.zeros((n, TANKS), np.int64)
        self.obs = np.zeros((n, TANKS, OBS), np.float32)
        self.reward, self.done = np.zeros((n, TANKS), np.float32), np.zeros((n, TANKS), np.uint8)
        self.tally = np.zeros((n, TANKS, 5))  # kills, deaths, own goals, wins, rounds (seat 0)
        for e in range(n):
            self.reset(e)

    def reset(self, e=0):
        reset(self.v[e], self.h[e], self.nxt[e], self.dist[e], self.tank[e], self.alive[e], self.power[e], self.burst[e],
              self.wait[e], self.stuck[e], self.shell[e], self.item[e], self.clock[e])

    def advance(self, keys):
        """Training step for all games at once."""
        advance(self.v, self.h, self.nxt, self.dist, self.tank, self.alive, self.power, self.burst, self.wait, self.stuck,
                self.shell, self.own, self.kind, self.item, self.clock, self.goal, self.patience, keys, self.obs, self.reward,
                self.done, self.tally)

    def tick(self, keys, e=0):
        """One tick of a live game. Returns who killed whom, what was picked up, and any laser beams."""
        killer, got = np.full(TANKS, -1, np.int64), np.zeros(TANKS, np.int64)
        beam, beam_n = np.empty((TANKS, 12, 2)), np.zeros(TANKS, np.int64)
        tick(self.v[e], self.h[e], self.nxt[e], self.dist[e], self.tank[e], self.alive[e], self.power[e], self.burst[e],
             self.wait[e], self.stuck[e], self.shell[e], self.own[e], self.kind[e], self.item[e], self.clock[e], keys,
             killer, got, beam, beam_n)
        return killer, got, [beam[i, :beam_n[i]] if beam_n[i] else None for i in range(TANKS)]

    def observe(self, e=0):
        observe(self.v[e], self.h[e], self.nxt[e], self.dist[e], self.tank[e], self.alive[e], self.power[e], self.burst[e],
                self.wait[e], self.stuck[e], self.shell[e], self.own[e], self.kind[e], self.item[e], self.goal[e], self.obs[e])
        return self.obs[e]
