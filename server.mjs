// Runs the match and streams it to the page: node server.mjs
import { spawn, execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import { isOver, newRound, playTurn, spawnItem } from './game.mjs';
import { OLLAMA, ROSTER, decide } from './agents.mjs';

const PORT = 4177;
const viewers = new Set();
const stats = ROSTER.map(() => ({ wins: 0, kills: 0, threats: 0, dodged: 0 }));
let id = 0;
let round = 0;
let log = []; // this round's messages, so a page that paused can pick up where it left
let setup = 'Starting Ollama';

function send(message) {
  log.push({ id: ++id, ...message });
  for (const res of viewers) res.write(`data: ${JSON.stringify(log.at(-1))}\n\n`);
}

function status(text) {
  setup = text;
  console.log(text);
  for (const res of viewers) res.write(`data: ${JSON.stringify({ type: 'setup', text })}\n\n`);
}

// Nobody watching means nobody playing: the models would only be heating the laptop.
const viewer = async () => { while (!viewers.size) await new Promise((r) => setTimeout(r, 200)); };

const FILES = { '/': 'public/index.html', '/game.mjs': 'game.mjs', '/display.woff2': 'public/display.woff2', '/text.woff2': 'public/text.woff2' };
const TYPES = { '.html': 'text/html; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.woff2': 'font/woff2' };

http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');
  if (url.pathname === '/events') {
    res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-store' });
    const after = Number(url.searchParams.get('after'));
    const missed = after ? log.filter((m) => m.id > after) : log.slice(-1);
    res.write(`data: ${JSON.stringify({ type: 'hello', roster: ROSTER, stats, setup })}\n\n`);
    for (const m of missed) res.write(`data: ${JSON.stringify(m)}\n\n`);
    viewers.add(res);
    req.on('close', () => viewers.delete(res));
    return;
  }
  const file = FILES[url.pathname];
  if (!file) return res.writeHead(404).end('Not found');
  res.writeHead(200, { 'content-type': TYPES[path.extname(file)], 'cache-control': 'no-cache' });
  res.end(await readFile(new URL(file, import.meta.url)));
}).listen(PORT, '127.0.0.1', () => console.log(`Turing Tanks: http://localhost:${PORT}`));

// A private Ollama on its own port: the desktop app's default keeps only 3 models loaded, and we need 4.
let ollama;
async function startOllama() {
  const up = () => fetch(`${OLLAMA}/api/version`).then((r) => r.ok, () => false);
  if (await up()) return;
  const installed = path.join(process.env.LOCALAPPDATA ?? '', 'Programs', 'Ollama', 'ollama.exe');
  ollama = spawn(existsSync(installed) ? installed : 'ollama', ['serve'], {
    stdio: 'ignore',
    env: { ...process.env, OLLAMA_HOST: new URL(OLLAMA).host, OLLAMA_MAX_LOADED_MODELS: '4', OLLAMA_NUM_PARALLEL: '1', OLLAMA_KEEP_ALIVE: '30m',
      LLAMA_ARG_SWA_FULL: '1' }, // without it Gemma re-reads its whole prompt every turn, 10 times slower
  });
  ollama.on('error', () => { status('Ollama is not installed. Get it free from ollama.com, then run npm start again.'); });
  for (let n = 0; n < 60; n++) {
    if (await up()) return;
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error('Ollama did not start');
}

async function pullModels() {
  const have = (await (await fetch(`${OLLAMA}/api/tags`)).json()).models.map((m) => m.name);
  for (const { model, label } of ROSTER) {
    if (have.includes(model)) continue;
    const res = await fetch(`${OLLAMA}/api/pull`, { method: 'POST', body: JSON.stringify({ model }) });
    let rest = '', shown = -1;
    for await (const chunk of res.body.pipeThrough(new TextDecoderStream())) {
      const lines = (rest + chunk).split('\n');
      rest = lines.pop();
      for (const line of lines.filter(Boolean)) {
        const p = JSON.parse(line);
        if (p.error) throw new Error(`Could not download ${label}: ${p.error}`);
        const pct = p.total ? Math.floor((100 * (p.completed ?? 0)) / p.total) : 0;
        if (pct !== shown) status(`Downloading ${label}: ${shown = pct}%`);
      }
    }
  }
}

function quit() {
  // Ollama's model processes outlive a plain kill on Windows, so take down the whole tree.
  if (ollama?.pid && process.platform === 'win32') try { execFileSync('taskkill', ['/pid', String(ollama.pid), '/t', '/f'], { stdio: 'ignore' }); } catch {}
  else ollama?.kill();
  process.exit();
}
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(signal, quit);

async function playRound() {
  const s = newRound(ROSTER.length);
  round++;
  log = [];
  while (!isOver(s)) {
    await viewer();
    spawnItem(s);
    const started = performance.now();
    const minds = await Promise.all(s.tanks.map((t, i) => (t.alive ? decide(s, i) : null)));
    const ms = Math.round(performance.now() - started);
    const before = structuredClone(s);
    const actions = minds.map((m) => m?.action ?? null);
    playTurn(s, actions);
    minds.forEach((m, i) => {
      if (!m) return;
      const fatal = m.options.filter((o) => o.fatal).length;
      if (!fatal || fatal === m.options.length) return; // no danger, or no way out
      stats[i].threats++;
      if (!m.options[m.choice]?.fatal) stats[i].dodged++;
    });
    for (const e of s.events) if (e.type === 'kill' && e.by !== e.victim) stats[e.by].kills++;
    const over = isOver(s);
    const alive = s.tanks.flatMap((t, i) => (t.alive ? [i] : []));
    const winner = over && alive.length === 1 ? alive[0] : null;
    if (winner !== null) stats[winner].wins++;
    send({ type: 'turn', round, state: before, actions, minds, ms, stats: structuredClone(stats), over, winner });
  }
}

try {
  await startOllama();
  await pullModels();
  status('Loading the four models into memory');
  await Promise.all(ROSTER.map((_, i) => decide(newRound(ROSTER.length), i, 300_000)));
  status('');
  for (;;) await playRound();
} catch (error) {
  console.error(error);
  status(`Stopped: ${error.message}. Run npm start again.`);
}
