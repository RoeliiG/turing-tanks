"""The language in which tactics are written, and the simulator's verdict on them."""
from train import FILE, Driver, np, torch
from sim import ALWAYS, NOTHING, RULES, TANKS, Arena

IF = ['always', 'my gun is loaded', 'my gun is empty', 'I have a weapon', 'a weapon is nearby', 'the closest enemy is near', 'the closest enemy is far',
      'the closest enemy cannot shoot', 'the closest enemy can shoot', 'only one enemy is left', 'all three enemies are left']
DO = ['attack the closest enemy', 'attack an enemy that cannot shoot', 'get the closest weapon', 'hide']


def say(tactic):
    lines = []
    for a, b, order in tactic:
        if order != NOTHING:
            when = ' and '.join(IF[c] for c in dict.fromkeys((a, b)) if c != ALWAYS)
            lines.append(f'{len(lines) + 1}. {"If " + when if when else "Otherwise"}: {DO[order]}.')
    return '\n'.join(lines)


def load(file=FILE):
    """A driver as it plays in the game: a little chance in its fingers."""
    net = Driver()
    net.load_state_dict({k: torch.from_numpy(w) for k, w in np.load(file).items() if k != 'moves'})

    @torch.no_grad()
    def drive(obs):
        return np.stack([(p.numpy() + 0.3 * np.random.gumbel(size=p.shape)).argmax(1) for p in net.heads(torch.from_numpy(obs))], 1)
    return drive


def play(table, who, drives, decisions, slip=0.0):
    """who[e, i]: which tactic of the table sits in seat i of game e. drives: one driver per tactic, or one for all.
    Returns per tactic: rounds won, decided rounds it was in, all rounds, kills, deaths, own goals, and how often each of its rules gave the order."""
    a = Arena(len(who))
    a.tactic[:], a.slip = np.asarray(table)[who], slip
    a.advance(np.zeros((*who.shape, 3), np.int64))
    a.tally[:], a.used[:] = 0, 0
    for _ in range(decisions):
        keys, live = np.zeros((*who.shape, 3), np.int64), a.alive > 0
        for n, drive in enumerate(drives):
            mine = live & (who == n) if len(drives) > 1 else live
            if mine.any():
                keys[mine] = drive(a.obs[mine])
        a.advance(keys)
    decided = np.repeat(a.tally[:, :, 3].sum(1), TANKS)
    add = lambda x: np.bincount(who.ravel(), np.asarray(x).ravel(), len(table))
    return add(a.tally[:, :, 3]), add(decided), add(np.repeat(a.tally[:, 0, 4], TANKS)), add(a.tally[:, :, 0]), add(a.tally[:, :, 1]), add(a.tally[:, :, 2]), np.stack([add(a.used[:, :, r]) for r in range(RULES + 1)], 1)
