"""The coaches: a bigger version of each commander writes its tactics and improves them from practice.

python coach.py <sessions>   goes on where coaches.json stops
python coach.py show         prints what a coach gets to read

They are only needed for this. In a match nobody has the time for models of this size.
"""
import json
import os
import sys
import time
import urllib.request

from sim import ALWAYS, ARMED, CLOSEST, COVER, CRATE_NEAR, EMPTY, FOE_EMPTY, FOE_FAR, FOE_LOADED, FOE_NEAR, HELPLESS, LOADED, MANY_LEFT, NOTHING, ONE_LEFT, RULES, SENSIBLE, TANKS, WEAPON
from tactics import DO, IF, load, np, play, say

URL = os.environ.get('COACHES', 'http://127.0.0.1:11500')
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
    'thoughts': {'type': 'string', 'maxLength': 500},
    'rules': {'type': 'array', 'minItems': 2, 'maxItems': RULES, 'items': {'type': 'object', 'required': ['if', 'and', 'then'], 'properties': {
        'if': {'type': 'string', 'enum': IF}, 'and': {'type': 'string', 'enum': [NONE_ELSE, *IF[1:]]}, 'then': {'type': 'string', 'enum': DO}}}}}}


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
    text += '\nFirst write down your thoughts in two or three sentences, then the rules.'
    body = {'model': model, 'messages': [{'role': 'user', 'content': text}], 'stream': False, 'format': SCHEMA, 'keep_alive': 0,
            'options': {'num_ctx': 4096, 'num_thread': 4, 'temperature': 0.7, 'seed': seed, 'num_predict': 700}}
    if model.startswith(('qwen3', 'deepseek')):
        body['think'] = False
    with urllib.request.urlopen(urllib.request.Request(URL + '/api/chat', json.dumps(body).encode(), {'content-type': 'application/json'}), timeout=900) as answer:
        said = json.loads(json.load(answer)['message']['content'])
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
    for n in range(min(map(len, log.values())), sessions):
        new = {}
        for name, tries in log.items():
            began = time.time()
            new[name] = hand_in(name, tries)
            new[name]['seconds'] = round(time.time() - began)
        # the new ones and the best so far, in the same games. The best of the others are among the partners.
        champions = {name: best(tries) for name, tries in log.items() if tries}
        tests = [*new.values(), *champions.values()]
        for s, how in zip(tests, practice([s['tactic'] for s in tests], SPARRING + [s['tactic'] for name, s in champions.items() if name != DICE])):
            for k, v in how.items():
                s[k] = np.add(s[k], v).tolist() if k in s else v
        for name, s in new.items():
            log[name].append(s)
            print(f"\nSession {n + 1}, {name} ({s['seconds']} s): {s['thoughts']}\n{result(s)}\n   +-{error(s):.1f}, best so far {100 * share(best(log[name])):.1f}%", flush=True)
        json.dump(log, open(LOG + '.tmp', 'w'), indent=1)
        os.replace(LOG + '.tmp', LOG)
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


if __name__ == '__main__':
    if sys.argv[1] == 'show':
        print(BRIEF)
    else:
        main(int(sys.argv[1]))
