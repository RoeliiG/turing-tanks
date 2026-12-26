"""The coaches: a bigger version of each commander writes its tactics and tries them out in practice.

python coach.py <sessions>   the coaches write and practise, that many times more. Without coaches.json they start from nothing
python coach.py drill        the commanders learn the best tactics of their coach, which writes tactics.json for the game
python coach.py league       the four teams play each other without the language models, but with the mistakes that each commander makes
python coach.py show         prints what a coach gets to read

They are only needed for this. In a match nobody has the time for models of this size.
"""
import json
import os
import re
import sys
import time

import commander
from sim import (ALWAYS, BLAST, BOMB, CHARGE, EMPTY, FOE_EMPTY, FOE_FAR, FOE_LOADED, FOE_NEAR, GATLING, HAS_GATLING, HAS_LASER, HASTE, HIDE, HOMING, HZ, LASER, LOADED,
                 MANY_LEFT, ONE_LEFT, ROUND, RULES, RUSH, SNIPE, STEP, TANKS, Arena)
from tactics import DO, FILE, IF, bare, known, lines, odds, say, whole
from train import FILE as DRIVER, Driver, np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, 'coaches.json')
COACHES = {'QWEN': 'qwen3:4b', 'GEMMA': 'gemma3:4b', 'LLAMA': 'llama3.2:3b', 'DEEPSEEK': 'deepseek-r1:8b'}
DICE = 'DICE'  # rolls its tactics. Whoever cannot beat it is not a good coach.
SHOWN = 24  # examples for a commander
GAMES, DECISIONS, MANY = 256, 6000, 3  # every coach hands in three proposals a session, and each is tested in about 900 rounds

SPARRING = [whole(rules) for rules in (
    [],
    [[ALWAYS, ALWAYS, SNIPE]],
    [[EMPTY, FOE_LOADED, HIDE], [ALWAYS, ALWAYS, SNIPE]],
    [[LOADED, ALWAYS, RUSH], [MANY_LEFT, ALWAYS, HIDE], [ALWAYS, ALWAYS, SNIPE]],
    [[HAS_LASER, ALWAYS, SNIPE], [HAS_GATLING, LOADED, RUSH], [ONE_LEFT, ALWAYS, RUSH], [EMPTY, FOE_NEAR, HIDE], [ALWAYS, ALWAYS, SNIPE]])]

BRIEF = f'''You are the coach of a robot tank. It fights against three other tanks. All four fight each other, and the last tank standing wins the round. If two or more are left after {ROUND // HZ} seconds, nobody wins.

HOW THE GAME WORKS
- The first round is in an open field, the second one between a few walls, the third one in a maze. Then it starts over.
- Every tank fires plain shells, one a second. Shells bounce off the walls. They also destroy the tank that fired them.
- Every tank also has a strong weapon: laser, gatling, missile or bomb. All four have different ones, and in every round they get other ones. A strong weapon fires once and then has to load again. That takes {CHARGE[LASER] / HZ:g} seconds for the laser, {CHARGE[GATLING] / HZ:g} for the gatling, {CHARGE[HOMING] / HZ:g} for the missile and {CHARGE[BOMB] / HZ:g} for the bomb.
- A tank that is destroyed explodes and destroys everybody within {BLAST:g} cells.
- A shot from close by is hard to dodge, for both sides.
- Your tank has a trained driver. It aims, shoots and dodges on its own, but it does not shoot while the order is to hide.

YOUR JOB
You write the tactics: two to six rules, with at least two different orders. Every two to three seconds your tank gets a new order. The rules are read from top to bottom, and only the first one that fits counts. When none fits, your tank rushes the closest enemy, unless your last rule is one for "always".
A rule has one or two conditions:
''' + '\n'.join(f'- {c}' + {EMPTY: ' (it is loading)', FOE_NEAR: ' (at most three cells away by road)', FOE_FAR: ' (four cells or more)'}.get(n, '') for n, c in enumerate(IF)) + f'''
and an order:
- {DO[RUSH]}: drives up to it and shoots.
- {DO[SNIPE]}: stays three to four cells away, where it can hit it, and shoots.
- {DO[HIDE]}: drives to the spot farthest from all enemies, dodges and does not shoot. Meanwhile its strong weapon loads {HASTE} times as fast.

Write tactics that win as many rounds as possible.'''
NONE_ELSE = 'nothing else'
RULE = {'if': {'type': 'string', 'enum': IF}, 'and': {'type': 'string', 'enum': [NONE_ELSE, *IF[1:]]}, 'then': {'type': 'string', 'enum': DO}}
SENTENCE = {'type': 'string', 'maxLength': 200}
SCHEMA = {'type': 'object', 'required': ['observation', 'idea', 'rules'], 'properties': {
    'observation': SENTENCE, 'idea': SENTENCE,
    'rules': {'type': 'array', 'minItems': 2, 'maxItems': RULES - 1, 'items': {'type': 'object', 'required': [*RULE], 'properties': RULE}}}}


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


def play(table, who, decisions, finds):
    """who[e, i]: which tactic of the table sits in seat i of game e. finds: the odds of its commander. Everybody has the same driver.
    Returns per tactic: rounds won, rounds, kills, deaths, own goals, by rule how long it was in force and the kills and deaths meanwhile,
    and by weapon the rounds won and the rounds."""
    a, drive = Arena(len(who)), load()
    a.tactic[:], a.finds[:] = np.array(table)[who], np.array(finds)[who]
    a.advance(np.zeros((*who.shape, 3), np.int64))
    a.tally[:], a.used[:], armed = 0, 0, np.zeros((len(table), 4, 2))
    for _n in range(decisions):
        keys, live = np.zeros((*who.shape, 3), np.int64), a.alive > 0
        keys[live] = drive(a.obs[live])
        weapon, before = a.gun[:, :, 1] - LASER, a.tally[:, :, 3:5].copy()  # the next round deals out others
        a.advance(keys)
        over = a.tally[:, 0, 4] > before[:, 0, 1]
        np.add.at(armed, (who[over], weapon[over]), np.stack([a.tally[over][:, :, 3] - before[over][:, :, 0], np.ones((over.sum(), TANKS))], -1))
    add = lambda x: np.bincount(who.ravel(), np.asarray(x).ravel(), len(table))
    kills, deaths, own, won = (add(a.tally[:, :, k]) for k in range(4))
    used = np.zeros((len(table), RULES, 3))
    np.add.at(used, who, a.used)
    return won, add(np.repeat(a.tally[:, 0, 4], TANKS)), kills, deaths, own, used, armed


def share(s):
    return s['won'] / s['rounds']


def error(s):
    return 196 * (share(s) * (1 - share(s)) / s['rounds']) ** 0.5


def best(tries):
    """The one that has won most, with a little less faith in those that have not played much yet."""
    return max(tries, key=lambda s: 100 * share(s) - error(s) / 2)


def trim(s):
    """Drops the rules that hardly ever counted. They only make the tactics harder to read and to follow."""
    rules, total = lines(s['tactic']), sum(u[0] for u in s['used'])
    keep = [n for n in range(len(rules) - 1) if s['used'][n][0] > total / 200] + [len(rules) - 1]
    s['tactic'], s['used'] = whole(rules[n] for n in keep), [s['used'][n] for n in keep] + [[0, 0, 0]] * (RULES - len(keep))


def result(s):
    """What a coach reads about one of its tactics."""
    rows, total = [], sum(u[0] for u in s['used'])
    for line, (decisions, kills, deaths) in zip(say(s['tactic']).split('\n'), s['used']):
        minutes = decisions * STEP / HZ / 60
        rows.append(f'{line} (in force {100 * decisions / total:.0f}% of the time' + (f': destroys {kills / minutes:.1f} tanks a minute, is destroyed {deaths / minutes:.1f} times a minute)' if minutes > 5 else ')'))
    return f"won {100 * share(s):.1f}% of the rounds\n" + '\n'.join(rows)


def scout():
    """What each order is worth in each situation. Every tank tells one thing apart, such as whether its weapon is empty, and has an order for either case.
    All combinations meet in the same games, so every round says something about both, and the orders in one line of the report can be compared."""
    splits, orders = ((EMPTY, LOADED), (FOE_NEAR, FOE_FAR), (FOE_EMPTY, FOE_LOADED), (ONE_LEFT, None), (MANY_LEFT, None)), range(len(DO))
    tests = [(one, other, first, then) for one, other in splits for first in orders for then in orders]
    table = [whole([[one, ALWAYS, first], [ALWAYS, ALWAYS, then]]) for one, _other, first, then in tests]
    won, rounds, *_rest, armed = play(table, np.random.randint(0, len(table), (GAMES, TANKS)), 5 * DECISIONS, [odds(np.eye(2)) for _tactic in table])
    worth = {}
    for (one, other, first, then), w, r, by_weapon in zip(tests, won, rounds, armed):
        for key, more in [((one, first), (w, r)), ((other, then), (w, r)), *(((c, first), more) for c, more in ((ALWAYS, (w, r)), *enumerate(by_weapon, HAS_LASER)) if first == then)]:
            worth[key] = np.add(worth.get(key, 0), more)
    share = {key: 100 * w / r for key, (w, r) in worth.items() if key[0] is not None}
    best = {c: sorted(orders, key=lambda order: -share[c, order]) for c in range(len(IF))}
    clear = sorted([c for c in best if c != ALWAYS], key=lambda c: share[c, best[c][1]] - share[c, best[c][0]])  # they cannot compare numbers in a table either, so this comes in words and sorted
    line = lambda c, when: (f'- If {when}, the best is: {DO[best[c][0]]} (won {share[c, best[c][0]]:.0f}% of the rounds). Second best: {DO[best[c][1]]} ({share[c, best[c][1]]:.0f}%). '
                            f'Worst: {DO[best[c][2]]} ({share[c, best[c][2]]:.0f}%).')
    return ('WHAT PRACTICE HAS SHOWN. In thousands of rounds, tanks tried out every order in every situation.\n' + line(ALWAYS, 'a tank gets the same order all the time')
            + '\nIt pays to tell the situations apart. The clearest results first:\n' + '\n'.join(line(c, IF[c]) for c in clear))


def ask(model, tries, report, seed, heat):
    """New tactics from a coach and what it thinks."""
    text = f'{BRIEF}\n\n{report}\n\n' + (f'YOUR BEST TACTICS SO FAR, {result(best(tries))}\n\n' if tries else '') + (
        'Now write better ones. Use what practice has shown. The order matters: when two rules fit, only the first one counts, so begin with the situations that decide a round.\n'
        'First one short sentence with your observation, then one short sentence with your idea, then the rules.')
    path, body = '/api/chat', {'model': model, 'messages': [{'role': 'user', 'content': text}], 'stream': False, 'format': SCHEMA, 'keep_alive': '5m',
                               'options': {'num_ctx': 4096, 'num_thread': 4, 'temperature': heat, 'seed': seed, 'num_predict': 700}}
    if model.startswith('qwen3'):
        body['think'] = False
    if model.startswith('deepseek'):  # it thinks for many minutes even when told not to, so its thinking is ended for it
        path, body['raw'], body['prompt'] = '/api/generate', True, f'<｜User｜>{text}<｜Assistant｜><think>\n\n</think>\n\n'
        del body['messages']
    said = json.load(commander.post(path, body, 900))
    said = json.loads(said['response'] if 'response' in said else said['message']['content'])
    rules = [[IF.index(r['if']), ALWAYS if r['and'] == NONE_ELSE else IF.index(r['and']), DO.index(r['then'])] for r in said['rules']]
    return f"{said['observation']} {said['idea']}", whole(rules)


def roll():
    rules = [[*np.random.choice(len(IF), 2, replace=False), np.random.randint(0, len(DO))] for _n in range(np.random.randint(2, RULES))]
    return whole([a, b if np.random.random() < 0.5 else ALWAYS, order] for a, b, order in rules)


def practice(tactics, partners, decisions=DECISIONS):
    """Every tactic plays the same number of games, against two of the partners and another one of these. A round that nobody wins is lost for all:
    otherwise the best plan is to wait until the others have shot each other, and with four such tanks nobody ever fights."""
    table, some = [*tactics, *partners], len(tactics)
    who, seats = np.random.randint(some, len(table), (GAMES, TANKS)), np.random.random((GAMES, TANKS)).argsort(1)
    for k in range(2):  # two of the new ones in every game, and two partners
        who[np.arange(GAMES), seats[:, k]] = np.random.permutation(np.arange(GAMES) % some)
    won, rounds, kills, deaths, _own, used, _armed = play(table, who, decisions, [careless(tactic) for tactic in table])
    return [{'rounds': int(rounds[n]), 'won': int(won[n]), 'kills': int(kills[n]), 'deaths': int(deaths[n]), 'used': used[n].astype(int).tolist()} for n in range(some)]


def hand_in(name, tries, report):
    """The proposals of this coach for a session, together with what it thinks. A coach that repeats itself gets a little more imagination."""
    new, old = [], {say(s['tactic']) for s in tries}
    for attempt in range(2 * MANY):
        began = time.time()
        try:
            thoughts, tactic = ('', roll()) if name == DICE else ask(COACHES[name], tries, report, 100 * len(tries) + attempt, 0.7 + 0.1 * attempt)
        except (ValueError, KeyError) as problem:  # the answer broke off in the middle
            print(f'  {name}: unusable answer, {problem}', flush=True)
            continue
        if len(lines(bare(tactic))) == 1:
            print(f'  {name}: always the same order', flush=True)
            continue
        if say(tactic) in old:
            print(f'  {name}: the same tactics again', flush=True)
            continue
        old.add(say(tactic))
        new.append({'thoughts': thoughts, 'tactic': tactic, 'seconds': round(time.time() - began)})
        if len(new) == MANY:
            break
    if name != DICE:
        commander.post('/api/generate', {'model': COACHES[name], 'keep_alive': 0})  # makes room for the next one
    return new


def main(sessions):
    log = json.load(open(LOG)) if os.path.exists(LOG) else {name: [] for name in [*COACHES, DICE]}
    done = max((s['session'] for tries in log.values() for s in tries), default=0)
    report = scout()
    print(report, flush=True)
    for n in range(done + 1, done + sessions + 1):
        # the best of every coach so far. The new ones play against them, and these are tested along with the new ones.
        champions = {name: best(tries) for name, tries in log.items() if tries}
        partners = SPARRING + [s['tactic'] for name, s in champions.items() if name != DICE]
        new = {}
        for name, tries in log.items():
            began = time.time()
            new[name] = [s | {'session': n} for s in hand_in(name, tries, report)]
            print(f"  {name} hands in {len(new[name])} after {time.time() - began:.0f} s", flush=True)
        tests = [*sum(new.values(), []), *champions.values()]
        for s, how in zip(tests, practice([s['tactic'] for s in tests], partners)):
            for k, v in how.items():
                s[k] = np.add(s[k], v).tolist() if k in s else v
            trim(s)
        for name, some in new.items():
            log[name] += some
        json.dump(log, open(LOG + '.tmp', 'w'), indent=1)
        os.replace(LOG + '.tmp', LOG)
        for name, some in new.items():
            for s in some:
                print(f"\nSession {n}, {name} ({s['seconds']} s): {s['thoughts']}\n{result(s)}\n   +-{error(s):.1f}", flush=True)
        print(f'\nBest after session {n}: ' + ', '.join(f'{name} {100 * share(best(tries)):.1f}% +-{error(best(tries)):.1f}' for name, tries in log.items()), flush=True)
    final = {name: best(tries)['tactic'] for name, tries in log.items()}
    match = [tactic for name, tactic in final.items() if name != DICE]
    print('\nThe best tactics of each in new games, because the best of several tries is always a bit lucky:')
    for name, s in sorted(zip(final, practice([*final.values()], SPARRING + match, 3 * DECISIONS)), key=lambda x: -share(x[1])):
        print(f'  {name:9} {100 * share(s):.1f}% +-{error(s):.1f}', flush=True)
    who = np.random.random((GAMES, TANKS)).argsort(1)  # everyone in every game, each time in other seats
    won, rounds, kills, *_rest = play(match, who, DECISIONS, [careless(tactic) for tactic in match])
    print(f'\nThe match itself, all four against each other: {rounds[0]:.0f} rounds, {GAMES * DECISIONS / 10 / rounds[0]:.0f} s each, {100 * (1 - won.sum() / rounds[0]):.0f}% without a winner')
    for name, w, k in zip(COACHES, won, kills):
        print(f'  {name:9} {100 * w / rounds[0]:.1f}% won, {k / rounds[0]:.2f} destroyed a round', flush=True)


def situations(match, rules, i):
    """What commander i would read in practice matches, as often as it comes up, by the rule that counts there. With each what every rule would have its tank do."""
    a, drive, found = Arena(64), load(), [[] for _rule in rules]
    a.tactic[:], a.finds[:] = match, [careless(tactic) for tactic in match]
    a.advance(np.zeros((64, TANKS, 3), np.int64))
    for n in range(4000):
        a.advance(drive(a.obs.reshape(-1, a.obs.shape[-1])).reshape(64, TANKS, 3))
        if n % 25 == 0:
            for e in np.flatnonzero((a.alive[:, i] > 0) & (a.alive.sum(1) > 1)):
                told, counts, means = commander.look(a, i, rules, e)
                found[counts].append((told, [do for do, _words in means]))
    return found


def show(found, rules, rng):
    """The examples for a commander: every rule about equally often, and as many kinds of situations as possible. What differs only in the names
    of tanks is the same kind to the rules, and so are the weapons when no rule asks which one it is."""
    names, kinds, chosen = {r['name']: 'X' for r in commander.ROSTER}, [{} for _rule in found], []
    if all(c < HAS_LASER for *when, _order in rules for c in when):
        names |= dict.fromkeys(commander.WEAPONS[1:], 'weapon')
    for some, by in zip(found, kinds):
        for told in sorted({told for told, _means in some}):
            by.setdefault(re.sub('|'.join(names), lambda m: names[m[0]], told), []).append(told)
    some, left = [n for n, by in enumerate(kinds) if by], [[] for _rule in found]
    for n in (some * SHOWN)[:SHOWN]:
        left[n] = left[n] or rng.permutation([*kinds[n]]).tolist()
        chosen.append((str(rng.choice(kinds[n][left[n].pop()])), n))
    return [chosen[k] for k in rng.permutation(SHOWN)]


def weigh(said, good):
    """Models this small have favourite numbers and say them whatever the report says. So each number gets a weight, the ones with which most orders
    are right, found by trying. The odds a commander gave in many situations, and whether each rule would have been right there."""
    weights, rows, one = np.ones(said.shape[1]), np.arange(len(said)), np.eye(said.shape[1])
    for step in (8, 4, 2, 1.4, 1.2) * 4:
        for n in range(len(weights)):
            weights = max((weights * factor ** one[n] for factor in (1, step, 1 / step)), key=lambda w: good[rows, (said * w).argmax(1)].sum())
    return weights / weights.max()


def learn(match, i):
    """Commander i tries out ten sets of examples and keeps the one with which it makes the fewest mistakes. Then it is asked about every situation
    that came up in practice, and the mistakes it still makes are written down, because the league is played with them."""
    name, rules, rng = commander.ROSTER[i]['name'], lines(match[i]), np.random.default_rng(1)
    found = situations(match, rules, i)
    everything = [(n, told, means) for n, some in enumerate(found) for told, means in some]
    test = [everything[k] for k in rng.integers(len(everything), size=150)]

    def tally(examples, asked):
        """The weights of its numbers, and how often it then picks which rule while another one counts. A mix-up after which the tank does the same all the same is none."""
        said, count = {}, np.zeros((len(rules), len(rules)))
        for _n, told, _means in asked:
            if told not in said:  # there is no chance in it, so once is enough for each
                said[told], _took = commander.ask(i, commander.brief(rules, examples), told, [1] * len(rules), 300)
                if not said[told]:  # shortcut: in the game the tank carries on as before, here it takes the first rule. Look into it if this ever shows up
                    print(f'  {name} gave no clear answer', flush=True)
                    said[told] = [0] * len(rules)
        odds, good = np.array([said[told] for _n, told, _means in asked]), np.array([[do == means[n] for do in means] for n, _told, means in asked])
        weights = weigh(odds, good)
        for (n, *_), pick, fits in zip(asked, (odds * weights).argmax(1), good):
            count[n, n if fits[pick] else pick] += 1
        return weights, count
    sets = [show(found, rules, rng) for _set in range(10)]
    scores = [tally(examples, test)[1].trace() / len(test) for examples in sets]
    examples = sets[int(np.argmax(scores))]
    weights, count = tally(examples, everything)
    often, obeys = count.sum(1), count.trace() / count.sum()
    count[often == 0] = np.eye(len(rules))[often == 0]  # never seen, so never seen to go wrong
    finds = (count / count.sum(1, keepdims=True)).round(3).tolist()
    print(f"\n{name} does what its coach wants in {100 * obeys:.0f}% of {len(everything)} situations, {len({told for _n, told, _means in everything})} different ones "
          + '(ten sets of examples: ' + ' '.join(f'{100 * x:.0f}' for x in sorted(scores)) + f')\n{say(whole(rules))}\n'
          + '\n'.join(f'  while {n + 1} counts, {100 * often[n] / often.sum():.0f}% of the time: ' + ', '.join(f'{100 * p:.0f}% rule {m + 1}' for m, p in enumerate(row) if p)
                      for n, row in enumerate(finds)) + f"\n  weights {' '.join(f'{w:.3f}' for w in weights)}", flush=True)
    return {'rules': rules, 'examples': examples, 'weights': [float(f'{w:.3g}') for w in weights], 'finds': finds, 'obeys': round(float(obeys), 3)}


def drill():
    """The commanders learn the best tactics of their coaches."""
    log = json.load(open(LOG))
    match = [bare(best(log[r['name']])['tactic']) for r in commander.ROSTER]
    store({r['name']: learn(match, i) for i, r in enumerate(commander.ROSTER)})


def store(learned):
    with open(FILE + '.tmp', 'w', encoding='utf8') as file:
        json.dump(learned, file, indent=1)
    os.replace(FILE + '.tmp', FILE)


def league(decisions=10 * DECISIONS):  # 72,000 rounds, or the first two cannot be told apart
    learned = known()
    teams = [learned[r['name']] for r in commander.ROSTER]
    who = np.random.random((GAMES, TANKS)).argsort(1)
    won, rounds, kills, deaths, goals, used, _armed = play([whole(t['rules']) for t in teams], who, decisions, [odds(t['finds']) for t in teams])
    print(f'{rounds[0]:.0f} rounds, {GAMES * decisions / 10 / rounds[0]:.0f} s each, {100 * (1 - won.sum() / rounds[0]):.0f}% without a winner')
    for i, (r, t) in enumerate(zip(commander.ROSTER, teams)):
        t['league'] = {'won': round(won[i] / rounds[i], 4), 'rounds': int(rounds[i])}
        right = sum(u * t['finds'][n][n] for n, u in enumerate(used[i][:len(t['rules']), 0])) / used[i][:, 0].sum()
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
