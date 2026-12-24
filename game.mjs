// Rules of the arena. Runs unchanged on the server, in the agents' forecasts and in the browser.
// Units are maze cells and turns. State is plain JSON, and a turn is deterministic given the actions.
export const W = 8, H = 6;
export const TICKS = 30; // per turn
const TANK_R = 0.3;
const FIRE_TICK = 5; // the turret swings round before it fires
const SHELL_R = 0.06;
const SHELL_SPEED = 2 / TICKS; // twice as fast as a tank
const SHELL_LIFE = 5 * TICKS;
const LASER_STEPS = 7 * TICKS;
const MAX_SHELLS = 3;
export const SUDDEN_DEATH = 20; // good dodgers can circle forever, so from this turn everyone has a laser
export const MAX_TURNS = 40;
export const POWERS = ['laser', 'spread', 'shield'];
export const DIRS = { north: [0, -1, 1], east: [1, 0, 2], south: [0, 1, 4], west: [-1, 0, 8] };
const OPPOSITE = { 1: 4, 2: 8, 4: 1, 8: 2 };

const cell = (x, y) => Math.floor(y) * W + Math.floor(x);
const isOpen = (s, x, y, bit) => (s.open[cell(x, y)] & bit) !== 0;
const pick = (list) => list[Math.floor(Math.random() * list.length)];

export function newRound(count = 4) {
  const open = new Array(W * H).fill(0); // bitmask of the sides you can leave each cell by
  const carve = (x, y, [dx, dy, bit]) => {
    open[cell(x, y)] |= bit;
    open[cell(x + dx, y + dy)] |= OPPOSITE[bit];
  };
  const inside = (x, y) => x >= 0 && y >= 0 && x < W && y < H;
  const stack = [[0, 0]];
  const seen = new Set([0]);
  while (stack.length) {
    const [x, y] = stack.at(-1);
    const next = Object.values(DIRS).filter(([dx, dy]) => inside(x + dx, y + dy) && !seen.has(cell(x + dx, y + dy)));
    if (!next.length) { stack.pop(); continue; }
    const dir = pick(next);
    carve(x, y, dir);
    seen.add(cell(x + dir[0], y + dir[1]));
    stack.push([x + dir[0], y + dir[1]]);
  }
  // A perfect maze has one route everywhere, so nobody could dodge. Knock out extra walls to make loops.
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (const dir of [DIRS.east, DIRS.south])
    if (inside(x + dir[0], y + dir[1]) && Math.random() < 0.4) carve(x, y, dir);

  const corners = [[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]].sort(() => Math.random() - 0.5);
  const tanks = corners.slice(0, count).map(([x, y]) => {
    const angle = x ? Math.PI : 0;
    return { x: x + 0.5, y: y + 0.5, angle, turret: angle, alive: true, power: null, shield: false };
  });
  return { open, tanks, shells: [], items: [], turn: 0, tick: 0, events: [] };
}

export const legalMoves = (s, t) => Object.keys(DIRS).filter((d) => isOpen(s, t.x, t.y, DIRS[d][2]));

// Call before each turn.
export function resupply(s) {
  if (s.turn >= SUDDEN_DEATH) for (const t of s.tanks) t.power = 'laser';
  if (s.items.length >= 2 || s.turn % 4 !== 2) return;
  const free = [];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++)
    if (![...s.tanks.filter((t) => t.alive), ...s.items].some((o) => cell(o.x, o.y) === cell(x, y))) free.push([x, y]);
  const [x, y] = pick(free);
  s.items.push({ x: x + 0.5, y: y + 0.5, type: pick(POWERS) });
}

// Moves a shell one tick. Returns true if it bounced.
function advance(s, b) {
  let bounced = false;
  const nx = b.x + b.vx;
  if (Math.floor(nx + Math.sign(b.vx) * SHELL_R) !== Math.floor(b.x) && !isOpen(s, b.x, b.y, b.vx > 0 ? 2 : 8)) {
    b.vx = -b.vx;
    bounced = true;
  } else b.x = nx;
  const ny = b.y + b.vy;
  if (Math.floor(ny + Math.sign(b.vy) * SHELL_R) !== Math.floor(b.y) && !isOpen(s, b.x, b.y, b.vy > 0 ? 4 : 1)) {
    b.vy = -b.vy;
    bounced = true;
  } else b.y = ny;
  return bounced;
}

const struck = (s, b) => s.tanks.findIndex((t) => t.alive && Math.hypot(t.x - b.x, t.y - b.y) < TANK_R);

const makeShell = (t, owner, angle) => ({
  x: t.x + Math.cos(angle) * 0.4, y: t.y + Math.sin(angle) * 0.4,
  vx: Math.cos(angle) * SHELL_SPEED, vy: Math.sin(angle) * SHELL_SPEED, owner, life: SHELL_LIFE,
});

function damage(s, victim, by) {
  const t = s.tanks[victim];
  const type = t.shield ? 'block' : 'kill';
  if (t.shield) t.shield = false; else t.alive = false;
  s.events.push({ tick: s.tick, type, victim, by, x: t.x, y: t.y });
}

// Follows a shot from tank `i` until it hits someone or runs out of steps.
export function trace(s, i, angle, steps) {
  const b = makeShell(s.tanks[i], i, angle);
  const path = [[b.x, b.y]];
  for (let n = 1; n <= steps; n++) {
    if (advance(s, b)) path.push([b.x, b.y]);
    const hit = struck(s, b);
    if (hit >= 0) return { hit, steps: n, path: [...path, [b.x, b.y]] };
  }
  return { hit: -1, steps, path: [...path, [b.x, b.y]] };
}

export const canFire = (s, i) => s.tanks[i].power === 'laser' || s.shells.filter((b) => b.owner === i).length < MAX_SHELLS;

// The quickest shot at each enemy that lands if they stay put, bank shots included.
export function findShots(s, i) {
  if (!canFire(s, i)) return [];
  const me = s.tanks[i];
  const steps = me.power === 'laser' ? LASER_STEPS : 3 * TICKS;
  const angles = s.tanks.filter((t, j) => t.alive && j !== i).map((t) => Math.atan2(t.y - me.y, t.x - me.x));
  for (let a = 0; a < 360; a += 3) angles.push((a * Math.PI) / 180);
  const best = {};
  for (const angle of angles) {
    const shot = trace(s, i, angle, steps);
    if (shot.hit < 0 || shot.hit === i || shot.steps >= (best[shot.hit]?.steps ?? Infinity)) continue;
    best[shot.hit] = { target: shot.hit, angle, steps: shot.steps, bounces: shot.path.length - 2 };
  }
  return Object.values(best);
}

// actions[i] is { type: 'move', dir } | { type: 'fire', angle } | { type: 'hold' }
export function beginTurn(s, actions) {
  s.events = [];
  s.tick = 0;
  const goal = s.tanks.map((t, i) => {
    const a = actions[i];
    const d = t.alive && a?.type === 'move' && DIRS[a.dir];
    return d && isOpen(s, t.x, t.y, d[2]) ? [t.x + d[0], t.y + d[1]] : [t.x, t.y];
  });
  // Tanks can't share a cell or swap through each other. Blocking one can block another, so repeat until settled.
  const same = (a, b) => cell(...a) === cell(...b);
  const here = (i) => [s.tanks[i].x, s.tanks[i].y];
  for (let settled = false; !settled;) {
    settled = true;
    goal.forEach((g, i) => goal.forEach((h, j) => {
      if (i === j || !s.tanks[i].alive || !s.tanks[j].alive || same(goal[i], here(i))) return;
      if (same(goal[i], goal[j]) || (same(goal[i], here(j)) && same(goal[j], here(i)))) {
        if (!same(goal[j], here(j))) goal[j] = here(j);
        goal[i] = here(i);
        settled = false;
      }
    }));
  }
  s.tanks.forEach((t, i) => {
    t.from = [t.x, t.y];
    t.to = goal[i];
    t.aim = t.alive && actions[i]?.type === 'fire' && canFire(s, i) ? actions[i].angle : null;
  });
}

function fire(s, i) {
  const t = s.tanks[i];
  const angle = t.aim;
  t.turret = angle;
  if (t.power === 'laser') {
    const beam = trace(s, i, angle, LASER_STEPS);
    s.events.push({ tick: s.tick, type: 'laser', by: i, path: beam.path });
    if (beam.hit >= 0) damage(s, beam.hit, i);
  } else {
    for (const off of t.power === 'spread' ? [-0.2, 0, 0.2] : [0]) s.shells.push(makeShell(t, i, angle + off));
    s.events.push({ tick: s.tick, type: 'fire', by: i, x: t.x + Math.cos(angle) * 0.4, y: t.y + Math.sin(angle) * 0.4 });
  }
  t.power = null;
}

export function tick(s) {
  s.tick++;
  const k = s.tick / TICKS;
  for (const t of s.tanks) {
    if (!t.alive) continue;
    t.x = t.from[0] + (t.to[0] - t.from[0]) * k;
    t.y = t.from[1] + (t.to[1] - t.from[1]) * k;
    if (t.to[0] !== t.from[0] || t.to[1] !== t.from[1]) t.angle = Math.atan2(t.to[1] - t.from[1], t.to[0] - t.from[0]);
    const item = s.items.findIndex((o) => Math.hypot(o.x - t.x, o.y - t.y) < 0.35);
    if (item >= 0) {
      const [{ type, x, y }] = s.items.splice(item, 1);
      if (type === 'shield') t.shield = true; else t.power = type;
      s.events.push({ tick: s.tick, type: 'pickup', by: s.tanks.indexOf(t), power: type, x, y });
    }
  }
  if (s.tick === FIRE_TICK) {
    // Listed first, so two tanks that laser each other on the same tick both get their shot.
    const shooters = [...s.tanks.keys()].filter((i) => s.tanks[i].alive && s.tanks[i].aim !== null);
    for (const i of shooters) fire(s, i);
  }
  s.shells = s.shells.filter((b) => {
    if (advance(s, b)) s.events.push({ tick: s.tick, type: 'bounce', x: b.x, y: b.y });
    const hit = struck(s, b);
    if (hit >= 0) damage(s, hit, b.owner);
    return hit < 0 && --b.life > 0;
  });
  if (s.tick === TICKS) s.turn++;
}

export function playTurn(s, actions) {
  beginTurn(s, actions);
  while (s.tick < TICKS) tick(s);
  return s;
}

export const isOver = (s) => s.tanks.filter((t) => t.alive).length <= 1 || s.turn >= MAX_TURNS;

// Steps from every cell to (x, y) through the maze.
export function distances(s, x, y) {
  const dist = new Array(W * H).fill(Infinity);
  dist[cell(x, y)] = 0;
  const queue = [[Math.floor(x), Math.floor(y)]];
  for (const [cx, cy] of queue) for (const [dx, dy, bit] of Object.values(DIRS)) {
    if (!isOpen(s, cx, cy, bit) || dist[cell(cx + dx, cy + dy)] < Infinity) continue;
    dist[cell(cx + dx, cy + dy)] = dist[cell(cx, cy)] + 1;
    queue.push([cx + dx, cy + dy]);
  }
  return (px, py) => dist[cell(px, py)];
}
