"""Teaches the driver by reinforcement learning (PPO self-play): python train.py <minutes> [--resume]

All four seats share one network. In a quarter of the games two seats are driven by an older copy of it, so the
driver has to beat its past selves too instead of chasing its own latest habit. Writes driver.npz.
"""
import os
import sys
import time

import numpy as np
import torch
from torch import nn

from sim import ATTACK, NEAR_SHELLS, OBS, RAYS, STEP, HZ, TANKS, Arena

GAMES, LENGTH, EPOCHS, BATCH = 256, 64, 3, 8192
OLD_GAMES = 64  # games in which seats 2 and 3 belong to an older copy
GAMMA, LAMBDA, CLIP = 0.99, 0.95, 0.2
KEYS = (3, 3, 2)  # forward/back, left/right, fire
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
        self.pi = nn.Sequential(layer(OBS, 160, 1.41), nn.Tanh(), layer(160, 160, 1.41), nn.Tanh(), layer(160, sum(KEYS), 0.01))
        self.v = nn.Sequential(layer(OBS, 160, 1.41), nn.Tanh(), layer(160, 160, 1.41), nn.Tanh(), layer(160, 1, 1.0))

    def heads(self, obs):
        return [torch.log_softmax(x, -1) for x in self.pi(obs).split(KEYS, -1)]

    def act(self, obs):
        picks, logp = [], 0
        for lp in self.heads(obs):
            a = torch.multinomial(lp.exp(), 1)
            logp = logp + lp.gather(-1, a)[:, 0]
            picks.append(a)
        return torch.cat(picks, -1), logp


def save(net):
    np.savez(FILE, **{k: v.numpy() for k, v in net.state_dict().items()})


def bot(obs):
    """The yardstick: follows the route it is given and shoots when the shot would land on an enemy."""
    way, aim = RAYS + 13, RAYS + 16 + 8 * (TANKS - 1) + 8 * NEAR_SHELLS + 6
    angle = np.arctan2(obs[:, way + 1], obs[:, way])
    keys = np.zeros((len(obs), 3), np.int64)
    keys[:, 1] = np.where(np.abs(angle) < 0.15, 0, np.where(angle > 0, 2, 1))
    keys[:, 0] = np.where(np.abs(angle) < 0.6, 1, 0)
    blocked = obs[:, RAYS] > 0
    keys[blocked, 0] = 2
    keys[:, 2] = (obs[:, aim] > 0) & (obs[:, aim + 1] == 0)
    return keys


@torch.no_grad()
def duel(net, rival, games=96, seconds=60):
    """Two seats each, under random orders. Returns the share of kills and wins that go to net, and its own-goal rate."""
    a = Arena(games)
    a.advance(np.zeros((games, TANKS, 3), np.int64))
    a.tally[:] = 0
    keys = np.zeros((games, TANKS, 3), np.int64)
    for _ in range(seconds * HZ // STEP):
        keys[:, :2] = net.act(torch.from_numpy(a.obs[:, :2].reshape(-1, OBS)))[0].numpy().reshape(games, 2, 3)
        other = a.obs[:, 2:].reshape(-1, OBS)
        keys[:, 2:] = (rival(other) if rival is bot else rival.act(torch.from_numpy(other))[0].numpy()).reshape(games, 2, 3)
        a.advance(keys)
    mine, theirs = a.tally[:, :2].sum((0, 1)), a.tally[:, 2:].sum((0, 1))
    return mine[0] / max(1, mine[0] + theirs[0]), mine[3] / max(1, mine[3] + theirs[3]), mine[2] / max(1, mine[1])


def main(minutes, resume):
    net = Driver()
    if resume:
        net.load_state_dict({k: torch.from_numpy(v) for k, v in np.load(FILE).items()})
    past = [{k: v.clone() for k, v in net.state_dict().items()}]
    old = Driver()
    opt = torch.optim.Adam(net.parameters(), 3e-4, eps=1e-5)
    arena = Arena(GAMES)
    arena.advance(np.zeros((GAMES, TANKS, 3), np.int64))
    shape = (LENGTH, GAMES, TANKS)
    B = {'obs': torch.zeros(*shape, OBS), 'keys': torch.zeros(*shape, 3, dtype=torch.long)}
    B |= {k: torch.zeros(shape) for k in ('logp', 'value', 'reward', 'done', 'live')}
    ours = torch.ones(GAMES, TANKS, dtype=torch.bool)
    ours[-OLD_GAMES:, 2:] = False
    start, steps, it = time.time(), 0, 0
    while (spent := (time.time() - start) / 60 / minutes) < 1:
        rate = 3e-4 * (1 - 0.85 * spent)
        opt.param_groups[0]['lr'] = rate
        entropy = 0.012 * (1 - spent) + 0.002
        old.load_state_dict(past[np.random.randint(len(past))])
        with torch.no_grad():
            for t in range(LENGTH):
                obs = torch.from_numpy(arena.obs.copy())
                flat = obs.view(-1, OBS)
                keys, logp = net.act(flat)
                keys = keys.view(GAMES, TANKS, 3)
                keys[-OLD_GAMES:, 2:] = old.act(obs[-OLD_GAMES:, 2:].reshape(-1, OBS))[0].view(OLD_GAMES, 2, 3)
                B['obs'][t], B['keys'][t], B['logp'][t] = obs, keys, logp.view(GAMES, TANKS)
                B['value'][t] = net.v(flat).view(GAMES, TANKS)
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
                heads = net.heads(obs[pick])
                new = sum(lp.gather(-1, keys[pick, n:n + 1])[:, 0] for n, lp in enumerate(heads))
                spread = -sum((lp.exp() * lp).sum(-1) for lp in heads).mean()
                a = adv[pick]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (new - logp[pick]).exp()
                loss = (-torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
                        + 0.5 * (net.v(obs[pick])[:, 0] - goal[pick]).pow(2).mean() - entropy * spread)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        it += 1
        if it % 25 == 0:
            past.append({k: v.clone() for k, v in net.state_dict().items()})
            past = past[-30:]
        if it % 50 == 0 or it == 1:
            save(net)
            kills, wins, own = duel(net, bot)
            played = arena.tally.sum((0, 1))
            arena.tally[:] = 0
            print(f'{(time.time() - start) / 60:5.1f} min  {steps / 1e6:6.1f}M decisions  vs bot: {kills:4.0%} of kills, {wins:4.0%} of wins, '
                  f'own goals {own:4.0%} of deaths  | self-play: {played[3] / max(1, played[4]):4.0%} of rounds decided, spread {spread.item():.2f}', flush=True)
    save(net)


if __name__ == '__main__':
    main(float(sys.argv[1]), '--resume' in sys.argv)
