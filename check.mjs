// Self-check for the rules: node check.mjs
import assert from 'node:assert/strict';
import { W, H, TICKS, DIRS, POWERS, newRound, playTurn, beginTurn, tick, findShots, legalMoves, spawnItem, distances } from './game.mjs';

const still = [null, null, null, null];
const any = (list) => list[Math.floor(Math.random() * list.length)];
let landed = 0;

for (let game = 0; game < 200; game++) {
  const s = newRound();
  const far = distances(s, 0.5, 0.5);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) assert(far(x, y) < Infinity, 'every cell is reachable');

  // Random play: nothing crosses a wall, leaves the maze, or shares a cell.
  for (let n = 0; n < 40; n++) {
    spawnItem(s);
    // A shot the solver promises must hit exactly that tank when nobody moves and no other shells are around.
    if (n % 3 === 2 && s.tanks[0].alive && s.tanks[0].power !== 'laser') for (const shot of findShots(s, 0)) {
      const t = structuredClone({ ...s, shells: [], items: [] });
      t.tanks.forEach((k) => { k.shield = false; });
      t.tanks[0].power = null;
      const before = t.tanks.map((k) => k.alive);
      for (let m = 0; m < 4 && t.tanks.every((k, i) => k.alive === before[i]); m++) playTurn(t, m ? still : [{ type: 'fire', angle: shot.angle }]);
      assert.deepEqual(t.tanks.flatMap((k, i) => (k.alive === before[i] ? [] : [i])), [shot.target]);
      landed++;
    }
    beginTurn(s, s.tanks.map((t, i) => {
      const shots = findShots(s, i);
      return shots.length && Math.random() < 0.5 ? { type: 'fire', angle: any(shots).angle } : { type: 'move', dir: any(legalMoves(s, t)) };
    }));
    while (s.tick < TICKS) {
      const before = s.shells.map((b) => [b, Math.floor(b.x), Math.floor(b.y)]);
      tick(s);
      for (const [b, x, y] of before) {
        const dx = Math.floor(b.x) - x, dy = Math.floor(b.y) - y;
        if (!dx && !dy) continue;
        const open = (cx, cy, ddx, ddy) => s.open[cy * W + cx] & Object.values(DIRS).find((d) => d[0] === ddx && d[1] === ddy)[2];
        assert(!dx || open(x, y, dx, 0), 'shell went through a wall');
        assert(!dy || open(x + dx, y, 0, dy), 'shell went through a wall');
      }
    }
    const cells = s.tanks.filter((t) => t.alive).map((t) => `${t.x},${t.y}`);
    assert.equal(new Set(cells).size, cells.length, 'two tanks share a cell');
  }
}
assert(landed > 100);

// Two tanks that laser each other on the same tick both die; a shield soaks up one hit.
const duel = newRound();
duel.open = duel.open.map(() => 15);
duel.tanks.forEach((t, i) => Object.assign(t, { x: [1.5, 4.5, 1.5, 6.5][i], y: [1.5, 1.5, 4.5, 4.5][i], power: 'laser' }));
duel.tanks[3].shield = true;
playTurn(duel, [{ type: 'fire', angle: 0 }, { type: 'fire', angle: Math.PI }, { type: 'fire', angle: 0 }, null]);
assert.deepEqual(duel.tanks.map((t) => t.alive), [false, false, true, true]);
assert.equal(duel.tanks[3].shield, false);
assert.equal(POWERS.length, 3);
console.log(`ok: 200 games, ${landed} promised shots all landed`);
