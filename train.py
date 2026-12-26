"""Teaches the driver by reinforcement learning (PPO self-play): python train.py <minutes> [--new]

It goes on with driver.npz. With --new it starts from random numbers instead, and driver.npz and drivers/ are
replaced within seconds.

All seats share one network. In a quarter of the games half of them are driven by an older copy of it, so the
driver has to beat its past selves too instead of chasing its own latest habit. Writes driver.npz, and on the way
the stages in drivers/ that the page can put in its place.
"""
import os
import shutil
import sys
import time

os.environ |= {'OMP_WAIT_POLICY': 'passive', 'KMP_BLOCKTIME': '0'}  # or the threads of numba and torch spin while they wait for each other

import numpy as np
import torch
from torch import nn

from sim import (AIMS, AT_AIM, AT_BANK, AT_BLOCK, AT_DODGE, AT_FOES, AT_FUSE, AT_HABIT, AT_LATER, AT_THREATS, AT_WAY, CAN_FIRE, FOE, HZ, KINDS, NEAR_SHELLS, OBS, RAYS,
                 STEP, TANKS, THREAT, Arena)

GAMES, LENGTH, EPOCHS, BATCH = 256, 64, 2, 8192
OLD_GAMES, HALF = 64, TANKS // 2  # games in which the second half of the seats belongs to an older copy
GAMMA, LAMBDA, CLIP = 0.995, 0.95, 0.2  # looks about 20 seconds ahead, which is most of a round
WEAPONS = ('shell', 'laser', 'gatling', 'missile', 'bomb', 'shard', 'blast')
WIDTH = 512
KEYS = (3, 5, 2)  # forward/back, left/right/tap left/tap right, fire
STAGES = (0, 0.5, 1, 2, 4, 10)  # million moves after which a copy stays behind. Later ones win more, but look the same.
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'driver.npz')

torch.set_num_threads(4)


def layer(a, b, gain):
    m = nn.Linear(a, b)
    nn.init.orthogonal_(m.weight, gain)
    nn.init.zeros_(m.bias)
    return m


class Driver(nn.Module):
    def __init__(self):
        super().__init__()
        body = lambda out, gain: nn.Sequential(layer(OBS, WIDTH, 1.41), nn.Tanh(), layer(WIDTH, WIDTH, 1.41), nn.Tanh(), layer(WIDTH, out, gain))
        self.pi, self.v = body(sum(KEYS), 0.01), body(1, 1.0)

    def heads(self, obs):
        go, turn, fire = self.pi(obs).split(KEYS, -1)
        fire = torch.stack([fire[:, 0], fire[:, 1] - 1e9 * (1 - obs[:, CAN_FIRE])], -1)  # an empty gun has no trigger to learn
        return [torch.log_softmax(x, -1) for x in (go, turn, fire)]

    def act(self, obs):
        picks, logp = [], 0
        for lp in self.heads(obs):
            a = torch.multinomial(lp.exp(), 1)
            logp = logp + lp.gather(-1, a)[:, 0]
            picks.append(a)
        return torch.cat(picks, -1), logp


# The same scene in a mirror: where each number comes from and its sign, and what left and right become. The game has no
# handedness, so showing the network both versions of everything teaches it twice as much per round played.
FLIP, SIGN, TURNED = np.arange(OBS), np.ones(OBS, np.float32), torch.tensor([0, 2, 1, 4, 3])
FLIP[:RAYS] = -np.arange(RAYS) % RAYS
FLIP[AT_BANK:] = AT_BANK + FLIP[:RAYS]
FLIP[AT_BLOCK + 2:AT_BLOCK + 4] = AT_BLOCK + 3, AT_BLOCK + 2
FLIP[AT_AIM:AT_DODGE] = (AT_AIM + 3 * np.arange(AIMS)[::-1, None] + np.arange(3)).ravel()
for ways in (AT_DODGE, AT_LATER):
    FLIP[ways:ways + 9] = ways + np.array([0, 2, 1, 3, 5, 4, 6, 8, 7])
SIGN[[AT_WAY + 1, AT_HABIT + 1] + [AT_FOES + FOE * q + n for q in range(TANKS - 1) for n in (2, 4, 6)]
     + [AT_THREATS + THREAT * q + n for q in range(NEAR_SHELLS) for n in (2, 4)]] = -1


def save(net, moves):
    np.savez(FILE + '.tmp.npz', moves=moves, **{k: v.numpy() for k, v in net.state_dict().items()})
    os.replace(FILE + '.tmp.npz', FILE)  # never half a file


def keep(net, moves, name):
    """Leaves a stage behind: only the half that plays, in half the precision."""
    folder = os.path.join(os.path.dirname(FILE), 'drivers')
    if not moves:  # a new driver has a new past
        shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, name), moves=moves, **{k: v.numpy().astype(np.float16) for k, v in net.pi.state_dict(prefix='pi.').items()})


def bot(obs):
    """The yardstick: follows the route it is given and shoots when that would hit an enemy and not come back."""
    angle = np.arctan2(obs[:, AT_WAY + 1], obs[:, AT_WAY])
    off, side, aim = np.abs(angle), angle > 0, AT_AIM + 3 * (AIMS // 2)
    keys = np.zeros((len(obs), 3), np.int64)
    keys[:, 1] = np.where(off < 0.07, 0, np.where(off < 0.35, 3, 1) + side)
    keys[:, 0] = off < 0.6
    keys[obs[:, AT_BLOCK] > 0, 0] = 2
    keys[:, 2] = (obs[:, aim:aim + 2].max(1) > 0) & (obs[:, aim + 2] == 0) | (obs[:, AT_FUSE + 1] > 0.4) & (obs[:, AT_FUSE + 2] < 0.2)
    keys[obs[:, CAN_FIRE] == 0, 2] = 0
    return keys


@torch.no_grad()
def duel(net, rival, games=96, seconds=60):
    """Half the seats each, under random orders. Returns the share of kills and wins that go to net, and its own-goal rate."""
    a = Arena(games)
    a.advance(np.zeros((games, TANKS, 3), np.int64))
    a.tally[:] = 0
    keys = np.zeros((games, TANKS, 3), np.int64)
    for _ in range(seconds * HZ // STEP):
        keys[:, :HALF] = net.act(torch.from_numpy(a.obs[:, :HALF].reshape(-1, OBS)))[0].numpy().reshape(games, HALF, 3)
        other = a.obs[:, HALF:].reshape(-1, OBS)
        keys[:, HALF:] = (rival(other) if rival is bot else rival.act(torch.from_numpy(other))[0].numpy()).reshape(games, HALF, 3)
        a.advance(keys)
    mine, theirs = a.tally[:, :HALF].sum((0, 1)), a.tally[:, HALF:].sum((0, 1))
    return mine[0] / max(1, mine[0] + theirs[0]), mine[3] / max(1, mine[3] + theirs[3]), mine[2] / max(1, mine[1])


def main(minutes, new):
    net, before, heat = Driver(), 0, 1.0
    if not new:
        saved = dict(np.load(FILE))
        before, heat = int(saved.pop('moves')), 0.7  # it knows a lot already, so it learns and tries things more carefully
        net.load_state_dict({k: torch.from_numpy(v) for k, v in saved.items()})
    past = [{k: v.clone() for k, v in net.state_dict().items()}]
    old = Driver()
    opt = torch.optim.Adam(net.parameters(), 3e-4, eps=1e-5)
    arena = Arena(GAMES)
    arena.advance(np.zeros((GAMES, TANKS, 3), np.int64))
    shape = (LENGTH, GAMES, TANKS)
    B = {'obs': torch.zeros(*shape, OBS), 'keys': torch.zeros(*shape, 3, dtype=torch.long)}
    B |= {k: torch.zeros(shape) for k in ('logp', 'value', 'reward', 'done', 'live')}
    ours = torch.ones(GAMES, TANKS, dtype=torch.bool)
    ours[-OLD_GAMES:, HALF:] = False
    start, steps, it, stages = time.time(), 0, 0, [m for m in STAGES if m * 1e6 >= before]
    while (spent := (time.time() - start) / 60 / minutes) < 1:
        if stages and before + steps >= stages[0] * 1e6:
            keep(net, before + steps, f'{stages.pop(0)}M.npz')
        rate = 3e-4 * heat * (1 - 0.85 * spent)
        opt.param_groups[0]['lr'] = rate
        entropy = 0.012 * heat * (1 - spent) + 0.002
        old.load_state_dict(past[np.random.randint(len(past))])
        with torch.no_grad():
            for t in range(LENGTH):
                obs = torch.from_numpy(arena.obs.copy())
                flat = obs.view(-1, OBS)
                here = torch.from_numpy(arena.alive.reshape(-1) > 0)  # the dead need no thinking
                keys, logp, value = torch.zeros(len(flat), 3, dtype=torch.long), torch.zeros(len(flat)), torch.zeros(len(flat))
                keys[here], logp[here] = net.act(flat[here])
                value[here] = net.v(flat[here])[:, 0]
                keys = keys.view(GAMES, TANKS, 3)
                keys[-OLD_GAMES:, HALF:] = old.act(obs[-OLD_GAMES:, HALF:].reshape(-1, OBS))[0].view(OLD_GAMES, HALF, 3)
                B['obs'][t], B['keys'][t], B['logp'][t] = obs, keys, logp.view(GAMES, TANKS)
                B['value'][t] = value.view(GAMES, TANKS)
                B['live'][t] = torch.from_numpy(arena.alive.astype(np.float32)) * ours
                arena.advance(keys.numpy())
                B['reward'][t], B['done'][t] = torch.from_numpy(arena.reward), torch.from_numpy(arena.done.astype(np.float32))
            after = net.v(torch.from_numpy(arena.obs).view(-1, OBS)).view(GAMES, TANKS)
            gain, adv = torch.zeros(GAMES, TANKS), torch.zeros(shape)
            for t in reversed(range(LENGTH)):
                on = 1 - B['done'][t]
                delta = B['reward'][t] + GAMMA * after * on - B['value'][t]
                gain = delta + GAMMA * LAMBDA * on * gain
                adv[t], after = gain, B['value'][t]
        live = B['live'].view(-1) > 0
        obs, keys, logp = B['obs'].view(-1, OBS)[live], B['keys'].view(-1, 3)[live], B['logp'].view(-1)[live]
        adv = adv.view(-1)[live]
        goal = adv + B['value'].view(-1)[live]
        steps += len(obs)
        for _ in range(EPOCHS):
            for pick in torch.randperm(len(obs)).split(BATCH):
                seen, pressed = obs[pick], keys[pick]
                if np.random.random() < 0.5:
                    seen = seen[:, FLIP] * torch.from_numpy(SIGN)
                    pressed = torch.stack([pressed[:, 0], TURNED[pressed[:, 1]], pressed[:, 2]], 1)
                heads = net.heads(seen)
                new = sum(lp.gather(-1, pressed[:, n:n + 1])[:, 0] for n, lp in enumerate(heads))
                spread = -sum((lp.exp() * lp).sum(-1) for lp in heads).mean()
                a = adv[pick]
                a = (a - a.mean()) / (a.std(unbiased=False) + 1e-8)  # the last batch can be a single move, and that has no other spread
                ratio = (new - logp[pick]).exp()
                loss = (-torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
                        + 0.5 * (net.v(seen)[:, 0] - goal[pick]).pow(2).mean() - entropy * spread)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        it += 1
        if it % 25 == 0:
            past.append({k: v.clone() for k, v in net.state_dict().items()})
            past = past[-30:]
        if it % 50 == 0 or it == 1:
            save(net, before + steps)
            kills, wins, own = duel(net, bot)
            played = arena.tally.sum((0, 1))
            arena.tally[:] = 0
            print(f'{(time.time() - start) / 60:5.1f} min  {steps / 1e6:6.1f}M decisions  vs bot: {kills:4.0%} of kills, {wins:4.0%} of wins, '
                  f'own goals {own:4.0%} of deaths  | self-play: {played[3] / max(1, played[4]):4.0%} of rounds decided, {played[5] / max(1, played[4]) / HZ:4.1f}s each, '
                  f'own goals {played[2] / max(1, played[1]):4.0%}, off a wall {played[6 + 2 * KINDS] / max(1, played[0]):4.0%}, '
                  f'kills from {played[7 + 2 * KINDS] / max(1, played[0]):.1f} cells, {played[8 + 2 * KINDS] / max(1, played[0]):.0%} from under 2, spread {spread.item():.2f}', flush=True)
            print('          kills / own goals:  ' + ',  '.join(f'{name} {played[6 + n]:.0f}/{played[6 + KINDS + n]:.0f}' for n, name in enumerate(WEAPONS)), flush=True)
    save(net, before + steps)


if __name__ == '__main__':
    main(float(sys.argv[1]), '--new' in sys.argv)
