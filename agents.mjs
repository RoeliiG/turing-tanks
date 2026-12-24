// The four players. Code describes what each tank can see; the model alone decides what it does.
import { DIRS, distances, findShots, legalMoves, playTurn } from './game.mjs';

export const OLLAMA = 'http://127.0.0.1:11500';

// Any Ollama tag works here, and so does a Hugging Face GGUF: 'hf.co/<user>/<repo>:<quant>'.
export const ROSTER = [
  { name: 'QWEN', model: 'qwen3:0.6b', label: 'Qwen3 0.6B' },
  { name: 'GEMMA', model: 'gemma3:1b', label: 'Gemma 3 1B' },
  { name: 'LLAMA', model: 'llama3.2:1b-instruct-q4_K_M', label: 'Llama 3.2 1B' },
  { name: 'DEEPSEEK', model: 'deepseek-r1:1.5b', label: 'DeepSeek-R1 1.5B' },
];

const act = (i, action) => { const a = []; a[i] = action; return a; };

// Would tank i be hit by the shells now in the air, this turn or unavoidably on the next?
function forecast(s, i, action) {
  const after = structuredClone(s);
  after.tanks[i].shield = false;
  playTurn(after, act(i, action));
  if (!after.tanks[i].alive) return true;
  if (!after.shells.length) return false;
  const replies = [null, ...legalMoves(after, after.tanks[i]).map((dir) => ({ type: 'move', dir }))];
  return replies.every((r) => !playTurn(structuredClone(after), act(i, r)).tanks[i].alive);
}

// Everything tank i may do this turn, with the facts a player would see on screen.
// `key` is the word the model answers with. Tiny models pick far better by name than by letter or number.
export function look(s, i) {
  const me = s.tanks[i];
  const nearest = (list) => list.map((o) => distances(s, o.x, o.y)).sort((a, b) => a(me.x, me.y) - b(me.x, me.y))[0];
  const enemy = nearest(s.tanks.filter((t, j) => t.alive && j !== i));
  const item = nearest(s.items);
  const closer = (dist, x, y) => dist && dist(x, y) < dist(me.x, me.y);

  const options = findShots(s, i).map((shot) => ({
    action: { type: 'fire', angle: shot.angle },
    key: ROSTER[shot.target].name,
    name: `fire at ${ROSTER[shot.target].name}`,
    note: shot.bounces ? 'fire, bank shot' : 'fire, clear shot',
  }));
  for (const dir of legalMoves(s, me)) {
    const x = me.x + DIRS[dir][0], y = me.y + DIRS[dir][1];
    if (s.tanks.some((t, j) => j !== i && t.alive && t.x === x && t.y === y)) continue;
    const notes = [closer(item, x, y) && 'power-up this way', closer(enemy, x, y) && 'enemy this way'].filter(Boolean);
    options.push({ action: { type: 'move', dir }, key: dir, name: `move ${dir}`, note: notes.join(', ') || 'nothing there' });
  }
  options.push({ action: { type: 'hold' }, key: 'wait', name: 'wait', note: 'stay put' });
  for (const o of options) o.fatal = forecast(s, i, o.action);
  // Shuffled, so the order never hints at the answer.
  return options.map((o) => [Math.random(), o]).sort((a, b) => a[0] - b[0]).map(([, o]) => o);
}

const describe = (deadly, safe) => `Deadly: ${deadly.join(', ') || 'none'}\nSafe:\n${safe.join('\n')}\nYour safe pick?`;

// The fixed start of every prompt. Ollama reads it once and reuses it, so the examples cost nothing per turn.
const BRIEFING = [
  { role: 'system', content: `You drive a tank in a maze battle against three other tanks. Pick one option and answer with its name only.
1. Never pick a deadly option. A shell would destroy you.
2. If a safe option says fire, pick it.
3. Otherwise pick the safe option that goes toward a power-up or an enemy.
4. Wait only if nothing else is safe.` },
  ...[
    [['east', 'wait'], ['north (nothing there)', 'LLAMA (fire, clear shot)'], 'LLAMA'],
    [['wait', 'west'], ['south (nothing there)'], 'south'],
    [[], ['south (power-up this way)', 'wait (stay put)', 'north (nothing there)'], 'south'],
    [['QWEN', 'west', 'wait'], ['east (enemy this way)'], 'east'],
    [[], ['wait (stay put)', 'north (nothing there)', 'west (enemy this way)', 'GEMMA (fire, bank shot)'], 'GEMMA'],
    [['east', 'wait', 'south'], ['north (nothing there)'], 'north'],
    [[], ['DEEPSEEK (fire, clear shot)', 'wait (stay put)', 'south (enemy this way)'], 'DEEPSEEK'],
    [[], ['wait (stay put)', 'west (power-up this way, enemy this way)', 'north (nothing there)'], 'west'],
  ].flatMap(([deadly, safe, pick]) => [{ role: 'user', content: describe(deadly, safe) }, { role: 'assistant', content: pick }]),
];

// Asks model i for one word and reads how likely it found each option. No usable answer means standing still.
export async function decide(s, i, timeout = 30_000) {
  const options = look(s, i);
  const started = performance.now();
  const content = describe(options.filter((o) => o.fatal).map((o) => o.key), options.filter((o) => !o.fatal).map((o) => `${o.key} (${o.note})`));
  let tokens = [];
  try {
    const res = await fetch(`${OLLAMA}/api/chat`, {
      method: 'POST',
      signal: AbortSignal.timeout(timeout),
      body: JSON.stringify({
        model: ROSTER[i].model, messages: [...BRIEFING, { role: 'user', content }], stream: false, think: false,
        logprobs: true, top_logprobs: 20, options: { num_predict: 1, temperature: 0, num_ctx: 1024 },
      }),
    });
    const reply = await res.json();
    if (reply.error) throw new Error(`${ROSTER[i].label}: ${reply.error}`);
    tokens = reply.logprobs?.[0]?.top_logprobs ?? [];
  } catch (error) {
    if (error.name !== 'TimeoutError') throw error;
  }
  for (const o of options) o.p = 0;
  for (const { token, logprob } of tokens) {
    // One token is often only the start of a name ("GEM"), which is enough when it fits a single option.
    const start = token.trim().toLowerCase();
    const fits = start ? options.filter((o) => o.key.toLowerCase().startsWith(start)) : [];
    if (fits.length === 1) fits[0].p += Math.exp(logprob);
  }
  const total = options.reduce((sum, o) => sum + o.p, 0);
  for (const o of options) o.p = total ? o.p / total : 0;
  const choice = total ? options.reduce((best, o, n) => (o.p > options[best].p ? n : best), 0) : -1;
  return { options, choice, action: options[choice]?.action ?? { type: 'hold' }, ms: Math.round(performance.now() - started) };
}
