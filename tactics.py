"""The language in which the coaches write their tactics. No torch in here, because the game needs it too."""
import itertools
import json
import os

import numpy as np

from sim import ALWAYS, EMPTY, FOE_EMPTY, FOE_FAR, FOE_LOADED, FOE_NEAR, HAS_BOMB, HAS_GATLING, HAS_LASER, HAS_MISSILE, LOADED, MANY_LEFT, ONE_LEFT, REST, RULES

IF = ['always', 'my weapon is empty', 'my weapon is loaded', 'the closest enemy is near', 'the closest enemy is far', 'the weapon of the closest enemy is empty',
      'the weapon of the closest enemy is loaded', 'only one enemy is left', 'all three enemies are left',
      'my weapon is the laser', 'my weapon is the gatling', 'my weapon is the missile', 'my weapon is the bomb']
DO = ['rush the closest enemy', 'snipe at the closest enemy', 'hide']  # both in the order sim.py numbers them
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tactics.json')  # what every commander has to know, written by coach.py


def whole(rules):
    """A tactic with all the lines that the simulator wants."""
    return [[int(x) for x in rule] for rule in (*rules, *[REST] * RULES)][:RULES]


def lines(tactic):
    """The rules that can ever count, up to the first one that always does."""
    return tactic[:next(n for n, (a, b, _order) in enumerate(tactic) if a == b == ALWAYS) + 1]


def orders(rules):
    """What the tank does by these rules in every situation there can be."""
    done = []
    for weapon, gun, far, foe, left in itertools.product((HAS_LASER, HAS_GATLING, HAS_MISSILE, HAS_BOMB), (EMPTY, LOADED), (FOE_NEAR, FOE_FAR), (FOE_EMPTY, FOE_LOADED), (ONE_LEFT, None, MANY_LEFT)):
        true = {ALWAYS, weapon, gun, far, foe, left}
        done.append(next(order for a, b, order in rules if {a, b} <= true))
    return done


def bare(tactic):
    """The same tactics in as few rules as possible. Coaches like to write three in a row that all say the same, or one for "near" and one for "far"."""
    rules = lines(tactic)
    for n in reversed(range(len(rules))):  # can this one go, perhaps if another one drops a condition?
        rest = rules[:n] + rules[n + 1:]
        for some in [rest, *(rest[:m] + [[only, ALWAYS, order]] + rest[m + 1:] for m, (a, b, order) in enumerate(rest) for only in (a, b))]:
            fewer = lines(whole(some))
            if len(fewer) < len(rules) and orders(fewer) == orders(rules):
                return bare(whole(fewer))
    return whole(rules)


def say(tactic):
    said = []
    for n, (a, b, order) in enumerate(lines(tactic)):
        when = ' and '.join(IF[c] for c in dict.fromkeys((a, b)) if c != ALWAYS)
        said.append(f'{n + 1}. {"If " + when if when else "Otherwise"}: {DO[order]}.')
    return '\n'.join(said)


def odds(finds):
    """How likely a commander is to pick each rule while another one counts, as the simulator wants it: for all lines, added up from the first."""
    full = np.eye(RULES)
    full[:len(finds), :len(finds)] = finds
    return full.cumsum(1)


def known():
    with open(FILE, encoding='utf8') as file:
        return json.load(file)
