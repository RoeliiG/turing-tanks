"""The language in which the coaches write their tactics. No torch in here, because the game needs it too."""
import itertools
import json
import os

import numpy as np

from sim import ALWAYS, ARMED, CLOSEST, COVER, CRATE_NEAR, EMPTY, FOE_EMPTY, FOE_FAR, FOE_LOADED, FOE_NEAR, HELPLESS, LOADED, MANY_LEFT, ONE_LEFT, REST, RULES, WEAPON

IF = ['always', 'my gun is loaded', 'my weapon is empty', 'my weapon is loaded', 'a weapon is nearby', 'the closest enemy is near', 'the closest enemy is far',
      'the weapon of the closest enemy is empty', 'the weapon of the closest enemy is loaded', 'only one enemy is left', 'all three enemies are left']
DO = ['rush the closest enemy', 'snipe at the closest enemy from a distance', 'get the closest weapon', 'hide']  # both in the order sim.py numbers them
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tactics.json')  # what every commander has to know, written by coach.py


def whole(rules):
    """A tactic with all the lines that the simulator wants."""
    return [[int(x) for x in rule] for rule in (*rules, *[REST] * RULES)][:RULES]


def lines(tactic):
    """The rules that can ever count, up to the first one that always does."""
    return tactic[:next(n for n, (a, b, order) in enumerate(tactic) if a == b == ALWAYS and order != WEAPON) + 1]


def orders(rules):
    """What the tank does by these rules in every situation there can be."""
    done = []
    for gun, far, foe, left, crate, helpless in itertools.product((LOADED, EMPTY, ARMED), (FOE_NEAR, FOE_FAR), (FOE_EMPTY, FOE_LOADED), (1, 2, 3), (0, 1, 2), (0, 1)):
        if gun == ARMED and crate or helpless < (foe == FOE_EMPTY) or left == 1 and helpless and foe == FOE_LOADED:
            continue  # cannot happen: with a weapon there is nothing to get, and an enemy that cannot shoot has to be somebody
        true = {ALWAYS, gun, far, foe, {1: ONE_LEFT, 3: MANY_LEFT}.get(left), CRATE_NEAR if crate == 2 else None}
        order = next(o for a, b, o in rules if {a, b} <= true and (o != HELPLESS or helpless) and (o != WEAPON or crate))
        done.append(CLOSEST if order == HELPLESS and foe == FOE_EMPTY else order)
    return done


def bare(tactic):
    """The same tactics without the rules that change nothing. Coaches like to write three in a row that all say "attack the closest enemy"."""
    rules = lines(tactic)
    for n in reversed(range(len(rules) - 1)):
        if orders(rules[:n] + rules[n + 1:]) == orders(rules):
            rules = rules[:n] + rules[n + 1:]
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
