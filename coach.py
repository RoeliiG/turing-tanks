"""The coaches: a bigger version of each commander writes its tactics and improves them from practice.

python coach.py <sessions>   the coaches write, practise and improve, that many times more. Without coaches.json they start from nothing
python coach.py drill        the commanders learn the best tactics of their coach, which writes tactics.json for the game
python coach.py show         prints what a coach gets to read

They are only needed for this. In a match nobody has the time for models of this size.
"""
import json
import os
import sys
import time
import urllib.request

import commander
from sim import ALWAYS, ARMED, CLOSEST, COVER, CRATE_NEAR, EMPTY, FOE_EMPTY, FOE_FAR, FOE_LOADED, FOE_NEAR, HELPLESS, LOADED, MANY_LEFT, NOTHING, ONE_LEFT, RULES, SENSIBLE, TANKS, WEAPON, Arena
from tactics import DO, FILE, IF, say, tidy
from train import FILE as DRIVER, Driver, np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, 'coaches.json')
COACHES = {'QWEN': 'qwen3:4b', 'GEMMA': 'gemma3:4b', 'LLAMA': 'llama3.2:3b', 'DEEPSEEK': 'deepseek-r1:8b'}
DICE = 'DICE'  # rolls its tactics. Whoever cannot beat it is not a good coach.
GAMES, DECISIONS, SLIP = 256, 6000, 0.1  # a session is about 700 rounds for every tactic in it, and one order in ten is a slip of the commander

_ = [ALWAYS, ALWAYS, NOTHING]
SPARRING = [SENSIBLE, [[ALWAYS, ALWAYS, CLOSEST], _, _, _, _, _],
            [[EMPTY, FOE_LOADED, COVER], [FOE_EMPTY, ALWAYS, CLOSEST], [CRATE_NEAR, ALWAYS, WEAPON], [ALWAYS, ALWAYS, CLOSEST], _, _],
            [[ARMED, ALWAYS, CLOSEST], [CRATE_NEAR, FOE_FAR, WEAPON], [LOADED, ALWAYS, HELPLESS], [ONE_LEFT, ALWAYS, CLOSEST], [ALWAYS, ALWAYS, COVER], _],
            [[ARMED, ALWAYS, CLOSEST], [MANY_LEFT, ALWAYS, WEAPON], [LOADED, ALWAYS, CLOSEST], [ALWAYS, ALWAYS, COVER], _, _]]

BRIEF = f'''You are the coach of a robot tank. It fights against three other tanks in a small maze. All four fight each other, and the last tank standing wins the round. If two or more are left after 75 seconds, nobody wins.

HOW THE GAME WORKS
- A tank has only one shell. After a shot its gun is empty until that shell has hit a tank or is gone, which can take ten seconds. A tank with an empty gun cannot shoot.
- Shells bounce off the walls. They also destroy the tank that fired them.
- A shot from close by is hard to dodge, for both sides.
- Crates with weapons appear in the maze: laser, gatling gun, missile and bomb. A tank that has picked up a weapon can use it once, even while its own shell is still flying.
- Your tank has a trained driver. It aims, shoots and dodges on its own, but it only shoots while the order is to attack.

YOUR JOB
You write the tactics: two to six rules. Every two to three seconds your tank gets a new order. The rules are read from top to bottom, and only the first one that fits counts.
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
    'rules': {'type': 'array', 'minItems': 2, 'maxItems': RULES, 'items': {'type': 'object', 'required': ['if', 'and', 'then'], 'properties': {
        'if': {'type': 'string', 'enum': IF}, 'and': {'type': 'string', 'enum': [NONE_ELSE, *IF[1:]]}, 'then': {'type': 'string', 'enum': DO}}}}}}


def load(file=DRIVER):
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
    for _n in range(decisions):
        keys, live = np.zeros((*who.shape, 3), np.int64), a.alive > 0
        for n, drive in enumerate(drives):
            mine = live & (who == n) if len(drives) > 1 else live
            if mine.any():
                keys[mine] = drive(a.obs[mine])
        a.advance(keys)
    decided = np.repeat(a.tally[:, :, 3].sum(1), TANKS)
    add = lambda x: np.bincount(who.ravel(), np.asarray(x).ravel(), len(table))
    return add(a.tally[:, :, 3]), add(decided), add(np.repeat(a.tally[:, 0, 4], TANKS)), add(a.tally[:, :, 0]), add(a.tally[:, :, 1]), add(a.tally[:, :, 2]), np.stack([add(a.used[:, :, r]) for r in range(RULES + 1)], 1)


def share(s):
    return s['won'] / s['rounds']


def error(s):
    return 196 * (share(s) * (1 - share(s)) / s['rounds']) ** 0.5


def best(tries):
    return max(tries, key=share)


def result(s):
    """What a coach reads about one of its sessions."""
    gave = np.array(s['used']) / max(1, sum(s['used']))
    lines = [f'{line} (gave {100 * u:.0f}% of the orders)' for line, u in zip(say(s['tactic']).split('\n'), gave)]
    return (f"won {100 * share(s):.1f}% of the rounds, destroyed {s['kills'] / s['rounds']:.2f} enemies a round, was destroyed in {100 * s['deaths'] / s['rounds']:.0f}% of the rounds\n" + '\n'.join(lines))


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
    return said['thoughts'], (rules + [_] * RULES)[:RULES]


def roll():
    rules = [[*np.random.choice(len(IF), 2, replace=False), np.random.randint(0, len(DO))] for _n in range(np.random.randint(2, RULES))]
    return [[int(a), int(b) if np.random.random() < 0.5 else ALWAYS, int(o)] for a, b, o in rules] + [_] * (RULES - len(rules))


def practice(tactics, partners, decisions=DECISIONS):
    """Every tactic plays the same number of games, each time against three of the partners. A round that nobody wins is lost for all:
    otherwise the best plan is to wait until the others have shot each other, and with four such tanks nobody ever fights."""
    table, some = [*tactics, *partners], len(tactics)
    who = np.random.randint(some, len(table), (GAMES, TANKS))
    who[np.arange(GAMES), np.random.randint(0, TANKS, GAMES)] = np.arange(GAMES) % some
    won, _decided, rounds, kills, deaths, _own, used = play(table, who, [load()], decisions, SLIP)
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
    return {'thoughts': '', 'tactic': best(tries)['tactic'] if tries else [[ALWAYS, ALWAYS, CLOSEST], _, _, _, _, _]}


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
    won, _decided, rounds, kills, *_rest = play(match, who, [load()], DECISIONS, SLIP)
    print(f'\nThe match itself, all four against each other: {rounds[0]:.0f} rounds, {GAMES * DECISIONS / 10 / rounds[0]:.0f} s each, {100 * (1 - won.sum() / rounds[0]):.0f}% without a winner')
    for name, w, k in zip(COACHES, won, kills):
        print(f'  {name:9} {100 * w / rounds[0]:.1f}% won, {k / rounds[0]:.2f} destroyed a round', flush=True)


def situations(match, rules, i):
    """What commander i would read in practice matches, by the rule that counts there."""
    a, drive, found = Arena(64), load(), [set() for _rule in rules]
    a.tactic[:] = match
    a.advance(np.zeros((64, TANKS, 3), np.int64))
    for n in range(4000):
        a.advance(drive(a.obs.reshape(-1, a.obs.shape[-1])).reshape(64, TANKS, 3))
        if n % 25 == 0:
            for e in np.flatnonzero((a.alive[:, i] > 0) & (a.alive.sum(1) > 1)):
                told, counts, _means = commander.look(a, i, rules, e)
                found[counts].add(told)
    return [sorted(told) for told in found]


def pick(found, count, rng):
    """That many situations in which every rule has its say about equally often."""
    some = [n for n, told in enumerate(found) if told]
    chosen = [(str(rng.choice(found[n])), n) for n in (some * count)[:count]]
    return [chosen[k] for k in rng.permutation(count)]


def drill():
    """Every commander gets the sixteen examples with which it makes the fewest mistakes."""
    log, known = json.load(open(LOG)), {}
    match = [best(log[r['name']])['tactic'] for r in commander.ROSTER]
    for i, r in enumerate(commander.ROSTER):
        s, rng = best(log[r['name']]), np.random.default_rng(1)
        rules = tidy(s['tactic'], s['used'])
        found = situations(match, rules, i)
        test, final, top = pick(found, 40, rng), pick(found, 80, rng), (-1, None)

        def right(briefing, questions):
            hits = 0
            for told, counts in questions:
                chances, _took = commander.ask(i, briefing, told, rules)
                hits += bool(chances) and chances.index(max(chances)) == counts
            return hits / len(questions)
        for _set in range(6):
            examples = pick(found, 16, rng)
            top = max(top, (right(commander.brief(rules, examples), test), examples), key=lambda x: x[0])
        obeys = right(commander.brief(rules, top[1]), final)
        known[r['name']] = {'rules': rules, 'examples': top[1], 'obeys': obeys}
        print(f"\n{r['name']} finds the right rule in {100 * obeys:.0f}% of new situations ({100 * top[0]:.0f}% of those it was chosen by)\n{say(rules)}", flush=True)
    with open(FILE, 'w', encoding='utf8') as file:
        json.dump(known, file, indent=1)


if __name__ == '__main__':
    if 'COACHES' in os.environ:  # an Ollama that is already running
        commander.OLLAMA = os.environ['COACHES']
    elif sys.argv[1] != 'show':
        import server
        server.start_ollama()
        for model in [r['model'] for r in commander.ROSTER] if sys.argv[1] == 'drill' else COACHES.values():
            server.pull(model, model)
    sys.stdout.reconfigure(encoding='utf-8')  # DeepSeek falls into Chinese now and then
    if sys.argv[1] == 'show':
        print(BRIEF)
    elif sys.argv[1] == 'drill':
        drill()
    else:
        main(int(sys.argv[1]))
