"""Trains one driver for each coach, all at once: python rivals.py <minutes> <folder>

Every driver starts from driver.npz, or from where it stopped in <folder>. It learns by the same PPO and for the same points as in
train.py, but only from its own tank, which plays by the tactics of its own coach and with the mistakes of its own commander
(tactics.json). In a quarter of the games half of the tanks are driven by older copies, so that nobody only learns to beat the
others' latest habit.
"""
import ctypes
import os
import sys
import time

from train import CLIP, FILE, FLIP, GAMES, GAMMA, LAMBDA, LENGTH, OLD_GAMES, SIGN, TURNED, Driver, np, torch
from commander import ROSTER
from sim import HZ, OBS, TANKS, Arena
from tactics import known, odds, whole

EPOCHS, BATCH = 3, 4096
WARM = 12  # rounds of learning in which only the critic learns: it has to know what these tactics are worth before it may judge


def main(minutes, folder):
    plans = {r['name']: known()[r['name']] for r in ROSTER}
    os.makedirs(folder, exist_ok=True)
    nets, olds, moves = [Driver() for _ in plans], [Driver() for _ in plans], []
    for name, net in zip(plans, nets):
        own = os.path.join(folder, f'{name}.npz')
        saved = dict(np.load(own if os.path.exists(own) else FILE))
        moves.append(int(saved.pop('moves')))
        net.load_state_dict({k: torch.from_numpy(v) for k, v in saved.items()})
    copy = lambda net: {k: v.clone() for k, v in net.state_dict().items()}
    past, opts = [[copy(net)] for net in nets], [torch.optim.Adam(net.parameters(), 2e-4, eps=1e-5) for net in nets]
    arena = Arena(GAMES)
    arena.tactic[:], arena.finds[:] = [whole(p['rules']) for p in plans.values()], [odds(p['finds']) for p in plans.values()]
    arena.advance(np.zeros((GAMES, TANKS, 3), np.int64))
    arena.tally[:] = 0
    ours = torch.ones(GAMES, TANKS, dtype=torch.bool)
    ours[-OLD_GAMES:] = (torch.arange(OLD_GAMES)[:, None] + torch.arange(TANKS)) % 2 == 0
    shape = (LENGTH, GAMES, TANKS)
    B = {'obs': torch.zeros(*shape, OBS), 'keys': torch.zeros(*shape, 3, dtype=torch.long), 'live': torch.zeros(shape, dtype=torch.bool)}
    B |= {k: torch.zeros(shape) for k in ('logp', 'value', 'reward', 'done')}
    start, told, it = time.time(), time.time(), 0

    def save():
        for name, net, m in zip(plans, nets, moves):
            file = os.path.join(folder, f'{name}.npz')
            if not all(v.isfinite().all() for v in net.state_dict().values()):
                sys.exit(f'The driver of {name} is broken. Its file still holds the last good one.')
            np.savez(file + '.tmp.npz', moves=m, **{k: v.numpy() for k, v in net.state_dict().items()})
            os.replace(file + '.tmp.npz', file)

    while (spent := (time.time() - start) / 60 / minutes) < 1:
        rate, entropy = 2e-4 * (1 - 0.85 * spent), 0.008 * (1 - spent) + 0.002
        for old, seen in zip(olds, past):
            old.load_state_dict(seen[np.random.randint(len(seen))])
        with torch.no_grad():
            for t in range(LENGTH):
                obs, alive = torch.from_numpy(arena.obs.copy()), torch.from_numpy(arena.alive > 0)
                keys, logp, value = torch.zeros(GAMES, TANKS, 3, dtype=torch.long), torch.zeros(GAMES, TANKS), torch.zeros(GAMES, TANKS)
                for i, (net, old) in enumerate(zip(nets, olds)):
                    here, there = alive[:, i] & ours[:, i], alive[:, i] & ~ours[:, i]
                    keys[here, i], logp[here, i] = net.act(obs[here, i])
                    value[here, i] = net.v(obs[here, i])[:, 0]
                    if there.any():
                        keys[there, i] = old.act(obs[there, i])[0]
                B['obs'][t], B['keys'][t], B['logp'][t], B['value'][t], B['live'][t] = obs, keys, logp, value, alive & ours
                arena.advance(keys.numpy())
                B['reward'][t], B['done'][t] = torch.from_numpy(arena.reward), torch.from_numpy(arena.done.astype(np.float32))
            last = torch.from_numpy(arena.obs)
            after = torch.stack([net.v(last[:, i])[:, 0] for i, net in enumerate(nets)], 1)
            gain, adv = torch.zeros(GAMES, TANKS), torch.zeros(shape)
            for t in reversed(range(LENGTH)):
                on = 1 - B['done'][t]
                gain = B['reward'][t] + GAMMA * after * on - B['value'][t] + GAMMA * LAMBDA * on * gain
                adv[t], after = gain, B['value'][t]
        for i, (net, opt) in enumerate(zip(nets, opts)):
            opt.param_groups[0]['lr'] = rate
            live = B['live'][:, :, i]
            obs, keys, logp, edge, value = (B[k][:, :, i][live] if k != 'adv' else adv[:, :, i][live] for k in ('obs', 'keys', 'logp', 'adv', 'value'))
            goal = edge + value
            moves[i] += len(obs)
            for _ in range(EPOCHS):
                for pick in torch.randperm(len(obs)).split(BATCH):
                    seen, pressed = obs[pick], keys[pick]
                    if np.random.random() < 0.5:
                        seen = seen[:, FLIP] * torch.from_numpy(SIGN)
                        pressed = torch.stack([pressed[:, 0], TURNED[pressed[:, 1]], pressed[:, 2]], 1)
                    loss = 0.5 * (net.v(seen)[:, 0] - goal[pick]).pow(2).mean()
                    if it >= WARM:
                        heads = net.heads(seen)
                        new = sum(lp.gather(-1, pressed[:, n:n + 1])[:, 0] for n, lp in enumerate(heads))
                        a = edge[pick]
                        a = (a - a.mean()) / (a.std(unbiased=False) + 1e-8)  # the last batch can be a single move, and that has no other spread
                        ratio = (new - logp[pick]).exp()
                        loss = loss - torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean() + entropy * sum((lp.exp() * lp).sum(-1) for lp in heads).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
        it += 1
        if it % 25 == 0:
            past = [(seen + [copy(net)])[-30:] for seen, net in zip(past, nets)]
        if time.time() - told > 150 or (time.time() - start) / 60 >= minutes:
            told = time.time()
            save()
            s = arena.tally.sum(0)
            arena.tally[:] = 0
            rounds, won = max(1, s[0, 4]), max(1, s[:, 3].sum())
            print(f'{(told - start) / 60:5.1f} min, {sum(moves) / 1e6 / TANKS:.1f}M moves each, {rounds:.0f} rounds of {s[0, 5] / rounds / HZ:.0f} s, {won / rounds:.0%} decided', flush=True)
            for name, r in zip(plans, s):
                print(f'  {name:9} wins {r[3] / rounds:5.1%} of the rounds, kills {r[0] / rounds:.2f} a round, {r[18] / max(1, r[0]):.0%} of them off a wall, own goals {r[2] / max(1, r[1]):.0%} of its deaths', flush=True)
    save()


if __name__ == '__main__':
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # below normal, so that the laptop stays usable
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no going to sleep in the middle of it
    main(float(sys.argv[1]), sys.argv[2])
