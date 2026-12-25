"""The coaches: a bigger version of each commander writes its tactics and improves them from practice.

python coach.py <sessions>   the coaches write, practise and improve, that many times more. Without coaches.json they start from nothing
python coach.py drill        the commanders learn the best tactics of their coach, which writes tactics.json for the game
python coach.py league       the four teams play each other, each with its own driver and the mistakes its commander makes
python coach.py show         prints what a coach gets to read

They are only needed for this. In a match nobody has the time for models of this size.
"""
import json
import os
import sys
import time
import urllib.request

import commander
from sim import ALWAYS, ARMED, CLOSEST, COVER, CRATE_NEAR, EMPTY, FOE_EMPTY, FOE_FAR, FOE_LOADED, FOE_NEAR, HELPLESS, LOADED, MANY_LEFT, ONE_LEFT, RULES, TANKS, WEAPON, Arena
from tactics import DO, FILE, IF, known, lines, odds, say, tidy, whole
from train import FILE as DRIVER, Driver, np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, 'coaches.json')
COACHES = {'QWEN': 'qwen3:4b', 'GEMMA': 'gemma3:4b', 'LLAMA': 'llama3.2:3b', 'DEEPSEEK': 'deepseek-r1:8b'}
DICE = 'DICE'  # rolls its tactics. Whoever cannot beat it is not a good coach.
GAMES, DECISIONS = 256, 6000  # a session is about 700 rounds for every tactic in it

SPARRING = [whole(rules) for rules in (
    [[LOADED, ALWAYS, CLOSEST], [ARMED, ALWAYS, CLOSEST], [CRATE_NEAR, ALWAYS, WEAPON], [ALWAYS, ALWAYS, COVER]],
    [],
    [[EMPTY, FOE_LOADED, COVER], [FOE_EMPTY, ALWAYS, CLOSEST], [CRATE_NEAR, ALWAYS, WEAPON]],
    [[ARMED, ALWAYS, CLOSEST], [CRATE_NEAR, FOE_FAR, WEAPON], [LOADED, ALWAYS, HELPLESS], [ONE_LEFT, ALWAYS, CLOSEST], [ALWAYS, ALWAYS, COVER]],
    [[ARMED, ALWAYS, CLOSEST], [MANY_LEFT, ALWAYS, WEAPON], [LOADED, ALWAYS, CLOSEST], [ALWAYS, ALWAYS, COVER]])]

BRIEF = f'''You are the coach of a robot tank. It fights against three other tanks in a small maze. All four fight each other, and the last tank standing wins the round. If two or more are left after 75 seconds, nobody wins.

HOW THE GAME WORKS
- A tank has only one shell. After a shot its gun is empty until that shell has hit a tank or is gone, which can take ten seconds. A tank with an empty gun cannot shoot.
- Shells bounce off the walls. They also destroy the tank that fired them.
- A shot from close by is hard to dodge, for both sides.
- Crates with weapons appear in the maze: laser, gatling gun, missile and bomb. A tank that has picked up a weapon can use it once, even while its own shell is still flying.
- Your tank has a trained driver. It aims, shoots and dodges on its own, but it only shoots while the order is to attack.

YOUR JOB
You write the tactics: two to six rules. Every two to three seconds your tank gets a new order. The rules are read from top to bottom, and only the first one that fits counts. When none fits, your tank attacks the closest enemy.
A rule has one or two conditions:
''' + '\n'.join(f'- {c}' + {CRATE_NEAR: ' (closer than the closest enemy)', FOE_NEAR: ' (at most three cells away by road)', FOE_FAR: ' (four cells or more)',
                                    ARMED: ' (then my own gun counts as neither loaded nor empty)'}.get(n, '') for n, c in enumerate(IF)) + f'''
and an order:
- {DO[CLOSEST]}: drives up to it and shoots.
- {DO[HELPLESS]}: the closest one with an empty gun. The rule is skipped when there is none.
- {DO[WEAPON]}: drives to the crate and does not shoot on the way. The rule is skipped when there is none.
- {DO[COVER]}: drives to the spot farthest from all enemies, dodges and does not shoot.

Write the tactics with which your tank wins the most rounds.'''
NONE_ELSE = 'nothing else'
SCHEMA = {'type': 'object', 'required': ['thoughts', 'rules'], 'properties': {
    'thoughts': {'type': 'string', 'maxLength': 300},
    'rules': {'type': 'array', 'minItems': 2, 'maxItems': RULES - 1, 'items': {'type': 'object', 'required': ['if', 'and', 'then'], 'properties': {
        'if': {'type': 'string', 'enum': IF}, 'and': {'type': 'string', 'enum': [NONE_ELSE, *IF[1:]]}, 'then': {'type': 'string', 'enum': DO}}}}}}


def load(file=DRIVER):
    """A driver as it plays in the game: a little chance in its fingers."""
    net = Driver()
    net.load_state_dict({k: torch.from_numpy(w) for k, w in np.load(file).items() if k != 'moves'})

    @torch.no_grad()
    def drive(obs):
        return np.stack([(p.numpy() + 0.3 * np.random.gumbel(size=p.shape)).argmax(1) for p in net.heads(torch.from_numpy(obs))], 1)
    return drive


def careless(tactic, often=0.1):
    """The odds of a commander that takes any of its rules now and then instead of the one that counts."""
    k = len(lines(tactic))
    return odds(np.eye(k) * (1 - often) + often / k)


def play(table, who, drives, decisions, finds):
    """who[e, i]: which tactic of the table sits in seat i of game e. finds: the odds of its commander. drives: one driver per tactic, or one for all.
    Returns per tactic: rounds won, rounds, kills, deaths, own goals, and how often each of its rules counted."""
    a = Arena(len(who))
    a.tactic[:], a.finds[:] = np.array(table)[who], np.array(finds)[who]
    a.advance(np.zeros((*who.shape, 3), np.int64))
    a.tally[:], a.used[:] = 0, 0
    for _n in range(decisions):
        keys, live = np.zeros((*who.shape, 3), np.int64), a.alive > 0
        for n, drive in enumerate(drives):
            mine = live & (who == n) if len(drives) > 1 else live
            if mine.any():
                keys[mine] = drive(a.obs[mine])
        a.advance(keys)
    add = lambda x: np.bincount(who.ravel(), np.asarray(x).ravel(), len(table))
    kills, deaths, own, won = (add(a.tally[:, :, k]) for k in range(4))
    return won, add(np.repeat(a.tally[:, 0, 4], TANKS)), kills, deaths, own, np.stack([add(a.used[:, :, r]) for r in range(RULES)], 1)


def share(s):
    return s['won'] / s['rounds']


def error(s):
    return 196 * (share(s) * (1 - share(s)) / s['rounds']) ** 0.5


def best(tries):
    return max(tries, key=share)


def result(s):
    """What a coach reads about one of its sessions."""
    gave = np.array(s['used']) / max(1, sum(s['used']))
    rows = [f'{line} (gave {100 * u:.0f}% of the orders)' for line, u in zip(say(s['tactic']).split('\n'), gave)]
    return (f"won {100 * share(s):.1f}% of the rounds, destroyed {s['kills'] / s['rounds']:.2f} enemies a round, was destroyed in {100 * s['deaths'] / s['rounds']:.0f}% of the rounds\n" + '\n'.join(rows))


def ask(model, sessions, seed):
    text = BRIEF
    if sessions:
        top = sessions.index(best(sessions))
        shown = sorted({top, *range(len(sessions))[-3:]})  # the best one and the last three
        text += ('\n\nPRACTICE SO FAR, against sparring partners and the best tactics of the other coaches. An average tank wins about 23% of the rounds.\n'
                 + '\n'.join(f'Session {n + 1}{" (your best so far)" if n == top else ""}: {result(sessions[n])}' for n in shown)
                 + '\n\nNow improve your tactics. Look at which rules gave the orders and what came of it. Keep what works, change what does not, and do not hand in the same tactics again.')
    text += '\nFirst write down your thoughts in two or three English sentences, then the rules.'
    path, body = '/api/chat', {'model': model, 'messages': [{'role': 'user', 'content': text}], 'stream': False, 'format': SCHEMA, 'keep_alive': 0,
                               'options': {'num_ctx': 4096, 'num_thread': 4, 'temperature': 0.7, 'seed': seed, 'num_predict': 700}}
    if model.startswith('qwen3'):
        body['think'] = False
    if model.startswith('deepseek'):  # it thinks for many minutes even when told not to, so its thinking is ended for it
        path, body['raw'], body['prompt'] = '/api/generate', True, f'<｜User｜>{text}<｜Assistant｜><think>\n\n</think>\n\n'
        del body['messages']
    with urllib.request.urlopen(urllib.request.Request(commander.OLLAMA + path, json.dumps(body).encode(), {'content-type': 'application/json'}), timeout=900) as answer:
        said = json.load(answer)
    said = json.loads(said['response'] if 'response' in said else said['message']['content'])
    rules = [[IF.index(r['if']), ALWAYS if r['and'] == NONE_ELSE else IF.index(r['and']), DO.index(r['then'])] for r in said['rules']]
    return said['thoughts'], whole(rules)


def roll():
    rules = [[*np.random.choice(len(IF), 2, replace=False), np.random.randint(0, len(DO))] for _n in range(np.random.randint(2, RULES))]
    return whole([a, b if np.random.random() < 0.5 else ALWAYS, order] for a, b, order in rules)


def practice(tactics, partners, decisions=DECISIONS):
    """Every tactic plays the same number of games, each time against three of the partners. A round that nobody wins is lost for all:
    otherwise the best plan is to wait until the others have shot each other, and with four such tanks nobody ever fights."""
    table, some = [*tactics, *partners], len(tactics)
    who = np.random.randint(some, len(table), (GAMES, TANKS))
    who[np.arange(GAMES), np.random.randint(0, TANKS, GAMES)] = np.arange(GAMES) % some
    won, rounds, kills, deaths, _own, used = play(table, who, [load()], decisions, [careless(tactic) for tactic in table])
    return [{'rounds': int(rounds[n]), 'won': int(won[n]), 'kills': int(kills[n]), 'deaths': int(deaths[n]), 'used': [int(u) for u in used[n]]} for n in range(some)]


def hand_in(name, tries):
    """New tactics from this coach, together with what it thinks."""
    for attempt in range(4):
        try:
            thoughts, tactic = ('', roll()) if name == DICE else ask(COACHES[name], tries, 100 * len(tries) + attempt)
        except (ValueError, KeyError) as problem:  # the answer broke off in the middle
            print(f'  {name}: unusable answer, {problem}', flush=True)
            continue
        if tactic not in [s['tactic'] for s in tries]:
            return {'thoughts': thoughts, 'tactic': tactic}
        print(f'  {name}: the same tactics again', flush=True)
    print(f'  {name} has nothing new', flush=True)
    return {'thoughts': '', 'tactic': best(tries)['tactic'] if tries else whole([])}


def main(sessions):
    log = json.load(open(LOG)) if os.path.exists(LOG) else {name: [] for name in [*COACHES, DICE]}
    done = min(map(len, log.values()))
    for n in range(done, done + sessions):
        new = {}
        for name, tries in log.items():
            began = time.time()
            new[name] = hand_in(name, tries)
            new[name]['seconds'] = round(time.time() - began)
            print(f"  {name} hands in after {new[name]['seconds']} s", flush=True)
        # the new ones and the best so far, in the same games. The best of the others are among the partners.
        champions = {name: best(tries) for name, tries in log.items() if tries}
        tests = [*new.values(), *champions.values()]
        for s, how in zip(tests, practice([s['tactic'] for s in tests], SPARRING + [s['tactic'] for name, s in champions.items() if name != DICE])):
            for k, v in how.items():
                s[k] = np.add(s[k], v).tolist() if k in s else v
        for name, s in new.items():
            log[name].append(s)
        json.dump(log, open(LOG + '.tmp', 'w'), indent=1)
        os.replace(LOG + '.tmp', LOG)
        for name, s in new.items():
            print(f"\nSession {n + 1}, {name} ({s['seconds']} s): {s['thoughts']}\n{result(s)}\n   +-{error(s):.1f}, best so far {100 * share(best(log[name])):.1f}%", flush=True)
    final = {name: best(tries)['tactic'] for name, tries in log.items()}
    match = [tactic for name, tactic in final.items() if name != DICE]
    print('\nThe best tactics of each in new games, because the best of several tries is always a bit lucky:')
    for name, s in sorted(zip(final, practice([*final.values()], SPARRING + match, 2 * DECISIONS)), key=lambda x: -share(x[1])):
        print(f'  {name:9} {100 * share(s):.1f}% +-{error(s):.1f}', flush=True)
    who = np.random.random((GAMES, TANKS)).argsort(1)  # everyone in every game, each time in other seats
    won, rounds, kills, *_rest = play(match, who, [load()], DECISIONS, [careless(tactic) for tactic in match])
    print(f'\nThe match itself, all four against each other: {rounds[0]:.0f} rounds, {GAMES * DECISIONS / 10 / rounds[0]:.0f} s each, {100 * (1 - won.sum() / rounds[0]):.0f}% without a winner')
    for name, w, k in zip(COACHES, won, kills):
        print(f'  {name:9} {100 * w / rounds[0]:.1f}% won, {k / rounds[0]:.2f} destroyed a round', flush=True)


def situations(match, rules, i):
    """What commander i would read in practice matches, as often as it comes up, by the rule that counts there."""
    a, drive, found = Arena(64), load(), [[] for _rule in rules]
    a.tactic[:], a.finds[:] = match, [careless(tactic) for tactic in match]
    a.advance(np.zeros((64, TANKS, 3), np.int64))
    for n in range(4000):
        a.advance(drive(a.obs.reshape(-1, a.obs.shape[-1])).reshape(64, TANKS, 3))
        if n % 25 == 0:
            for e in np.flatnonzero((a.alive[:, i] > 0) & (a.alive.sum(1) > 1)):
                told, counts, _means = commander.look(a, i, rules, e)
                found[counts].append(told)
    return found


def pick(found, count, rng):
    """That many situations in which every rule has its say about equally often."""
    some = [n for n, told in enumerate(found) if told]
    chosen = [(str(rng.choice(found[n])), n) for n in (some * count)[:count]]
    return [chosen[k] for k in rng.permutation(count)]


def drill():
    """Every commander gets the sixteen examples with which it makes the fewest mistakes. Those it still makes are written down:
    the four drivers train with them, and the league is played with them."""
    log, learned = json.load(open(LOG)), {}
    match = [best(log[r['name']])['tactic'] for r in commander.ROSTER]
    for i, r in enumerate(commander.ROSTER):
        s, rng = best(log[r['name']]), np.random.default_rng(1)
        rules = tidy(s['tactic'], s['used'])
        found = situations(match, rules, i)
        new = set(rng.permutation(sorted({told for some in found for told in some}))[::2])  # half of them it only meets in the last test
        learn, last = ([[told for told in some if (told in new) == late] for some in found] for late in (False, True))
        test, top = pick(learn, 40, rng), (-1, None)

        def finds(examples, questions):
            """How often it picks each rule while another one counts, and what share of its picks is right."""
            tally = np.zeros((len(rules), len(rules)))
            for told, counts in questions:
                chances, _took = commander.ask(i, commander.brief(rules, examples), told, rules, 300)
                if not chances:  # shortcut: in the game the tank carries on as before, here it counts as the last rule. Look into it if this ever shows up
                    print(f"  {r['name']} gave no clear answer", flush=True)
                tally[counts, chances.index(max(chances)) if chances else -1] += 1
            return tally, tally.trace() / tally.sum()
        for _set in range(6):
            examples = pick(learn, 16, rng)
            top = max(top, (finds(examples, test)[1], examples), key=lambda x: x[0])
        tally, obeys = finds(top[1], pick(last, 40 * sum(map(bool, last)), rng))
        tally[tally.sum(1) == 0] = np.eye(len(rules))[tally.sum(1) == 0]  # never seen, so never seen to go wrong
        learned[r['name']] = {'rules': rules, 'examples': top[1], 'finds': (tally / tally.sum(1, keepdims=True)).round(3).tolist(), 'obeys': round(obeys, 3)}
        print(f"\n{r['name']} finds the right rule in {100 * obeys:.0f}% of new situations ({100 * top[0]:.0f}% of those its examples were chosen by)\n{say(whole(rules))}\n"
              + '\n'.join(f'  while {n + 1} counts: ' + ', '.join(f'{100 * p:.0f}% rule {m + 1}' for m, p in enumerate(row) if p) for n, row in enumerate(learned[r['name']]['finds'])), flush=True)
    store(learned)


def store(learned):
    with open(FILE + '.tmp', 'w', encoding='utf8') as file:
        json.dump(learned, file, indent=1)
    os.replace(FILE + '.tmp', FILE)


def league(decisions=2 * DECISIONS):
    learned = known()
    teams = [learned[r['name']] for r in commander.ROSTER]
    own = [os.path.join(HERE, 'drivers', f"{r['name']}.npz") for r in commander.ROSTER]
    who = np.random.random((GAMES, TANKS)).argsort(1)
    won, rounds, kills, deaths, goals, used = play([whole(t['rules']) for t in teams], who, [load(file if os.path.exists(file) else DRIVER) for file in own], decisions,
                                                   [odds(t['finds']) for t in teams])
    print(f'{rounds[0]:.0f} rounds, {GAMES * decisions / 10 / rounds[0]:.0f} s each, {100 * (1 - won.sum() / rounds[0]):.0f}% without a winner')
    for i, (r, t) in enumerate(zip(commander.ROSTER, teams)):
        t['league'] = {'won': round(won[i] / rounds[i], 4), 'rounds': int(rounds[i])}
        right = sum(u * t['finds'][n][n] for n, u in enumerate(used[i][:len(t['rules'])])) / used[i].sum()
        print(f"  {r['name']:9} wins {100 * won[i] / rounds[i]:.1f}% +-{error({'won': won[i], 'rounds': rounds[i]}):.1f}, {kills[i] / rounds[i]:.2f} kills a round, "
              f'{100 * goals[i] / deaths[i]:.0f}% of its deaths are own goals, obeys in {100 * right:.0f}%', flush=True)
    store(learned)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if 'COACHES' in os.environ:  # an Ollama that is already running
        commander.OLLAMA = os.environ['COACHES']
    elif sys.argv[1] not in ('show', 'league'):
        import server
        server.start_ollama()
        for model in [r['model'] for r in commander.ROSTER] if sys.argv[1] == 'drill' else COACHES.values():
            server.pull(model, model)
    sys.stdout.reconfigure(encoding='utf-8')  # DeepSeek falls into Chinese now and then
    if sys.argv[1] == 'show':
        print(BRIEF)
    elif sys.argv[1] in ('drill', 'league'):
        globals()[sys.argv[1]]()
    else:
        main(int(sys.argv[1]))
