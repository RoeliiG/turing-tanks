"""The language in which the coaches write their tactics. No torch in here, because the game needs it too."""
import json
import os

import numpy as np

from sim import ALWAYS, CLOSEST, COVER, REST, RULES

IF = ['always', 'my gun is loaded', 'my gun is empty', 'I have a weapon', 'a weapon is nearby', 'the closest enemy is near', 'the closest enemy is far',
      'the closest enemy cannot shoot', 'the closest enemy can shoot', 'only one enemy is left', 'all three enemies are left']
DO = ['attack the closest enemy', 'attack an enemy that cannot shoot', 'get the closest weapon', 'hide']  # both in the order sim.py numbers them
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tactics.json')  # what every commander has to know, written by coach.py


def whole(rules):
    """A tactic with all the lines that the simulator wants."""
    return [[int(x) for x in rule] for rule in (*rules, *[REST] * RULES)][:RULES]


def lines(tactic):
    """The rules that can ever count, up to the first one that always does."""
    return tactic[:next(n for n, (a, b, order) in enumerate(tactic) if a == b == ALWAYS and order in (CLOSEST, COVER)) + 1]


def say(tactic):
    said = []
    for n, (a, b, order) in enumerate(lines(tactic)):
        when = ' and '.join(IF[c] for c in dict.fromkeys((a, b)) if c != ALWAYS)
        said.append(f'{n + 1}. {"If " + when if when else "Otherwise"}: {DO[order]}.')
    return '\n'.join(said)


def tidy(tactic, used):
    """Without the rules that never counted in all the practice."""
    *some, last = lines(tactic)
    return [rule for rule, n in zip(some, used) if n] + [last]


def odds(finds):
    """How likely a commander is to pick each rule while another one counts, as the simulator wants it: for all lines, added up from the first."""
    full = np.eye(RULES)
    full[:len(finds), :len(finds)] = finds
    return full.cumsum(1)


def known():
    with open(FILE, encoding='utf8') as file:
        return json.load(file)
