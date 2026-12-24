"""The language in which the coaches write their tactics. No torch in here, because the game needs it too."""
import json
import os

from sim import ALWAYS, CLOSEST, NOTHING

IF = ['always', 'my gun is loaded', 'my gun is empty', 'I have a weapon', 'a weapon is nearby', 'the closest enemy is near', 'the closest enemy is far',
      'the closest enemy cannot shoot', 'the closest enemy can shoot', 'only one enemy is left', 'all three enemies are left']
DO = ['attack the closest enemy', 'attack an enemy that cannot shoot', 'get the closest weapon', 'hide']  # both in the order sim.py numbers them
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tactics.json')  # what every commander has to know, written by coach.py


def say(tactic):
    lines = []
    for a, b, order in tactic:
        if order != NOTHING:
            when = ' and '.join(IF[c] for c in dict.fromkeys((a, b)) if c != ALWAYS)
            lines.append(f'{len(lines) + 1}. {"If " + when if when else "Otherwise"}: {DO[order]}.')
    return '\n'.join(lines)


def tidy(tactic, used):
    """The rules that ever gave an order, and the one that nobody wrote down: when no rule fits, it is the closest enemy."""
    return [rule for rule, n in zip(tactic, used) if n] + [[ALWAYS, ALWAYS, CLOSEST]] * (used[-1] > 0)


def known():
    with open(FILE, encoding='utf8') as file:
        return json.load(file)
