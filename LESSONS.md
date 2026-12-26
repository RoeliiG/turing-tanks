# What went wrong, and what it taught

Most of the work on Turing Tanks was seeing something odd and finding out why. These are the thirteen most instructive cases: about very small language models, about training a neural network, about designing rules, and about measuring.

You can read them on their own. All you need to know is that every tank has a team of three:

- The **coach** is a big language model. Before the match it writes the tactics, a handful of rules like "If my weapon is the laser: snipe at the closest enemy."
- The **commander** is a small language model. During the match it picks the rule that counts, about every two seconds. That is the order.
- The **driver** is a small neural network that presses the keys ten times a second. It learned to drive, dodge and shoot by playing against itself, for points. It is the same in all four tanks.

[HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains all of this properly.

## About language models

### The models had no ideas of their own

At first there were no coaches. Every small model was supposed to come up with its own way to play. A test with 50 situations showed that it wouldn't work: nearly all of them wanted to attack the closest enemy, whatever the report said. And with other examples in front of it, LLAMA gave the same order as before in only 18% of the cases. Those were not opinions, only echoes of the examples.

The second idea was to let a bigger version of each model decide what its driver gets points for, and so give it a character. In a trial, characters from daredevil to coward all ended up driving much the same.

The third idea held: written tactics. With the same driver in all tanks, the best of 128 random tactics won 25 of 100 rounds, the worst 9. So tactics matter, and big models can write them.

*Lesson: test an idea before you build it. Two out of three were wrong.*

### Was it learning, or luck?

In an early version, a coach only read how many rounds its tactics had won. LLAMA went from 23 to 25 to 27% in three sessions, and that looked a lot like learning. It wasn't. After a few hundred rounds, luck alone is good for three points up or down, and in the next attempt it was the dice that reached 25%.

So the coaches got more to read: numbers for every single rule, then a table of what worked in which situation. Neither helped, because even a big language model finds it hard to pick the best number out of a table. What helped was to say the same thing in sentences, the clearest result first. In a direct comparison, tactics written after reading the table won 18% of the rounds, no more than the dice, and tactics written after reading the sentences 21%.

*Lesson: always let dice play along. Without them, luck looks like progress.*

### Small models imitate, they don't listen

At first the commanders got a list of all enemies with their distances, and clear instructions on how to choose. They gave the right order in only 16 to 29% of the cases. Finding the smallest number in a list was too much for them.

Three changes fixed that. The program does the comparing itself and hands over the result, "Closest enemy". The chat became a text to carry on. And solved examples took the place of instructions. Which examples a model gets matters a lot: sets that look equally good to a person made the difference between 79% and 91%. So every commander tries out ten sets and keeps the best one.

Even single words count. As long as the report called a weapon "charged" or "charging", the models were right in 54 to 79% of the cases. With "loaded" and "empty", two of them made no mistake at all in the same test.

*Lesson: with small models, show, don't tell. And measure, because nobody can see which examples are good.*

### DEEPSEEK quoted itself

In one test, DEEPSEEK said "Real tanks do not need a laser" six times out of sixteen, even after it had been hit by a bomb. The line came from the examples. For each occasion there were just two that were spoken by a tank called DEEPSEEK, and the model stuck to what it had supposedly said before. With more of them, it even began to invent: "Real tanks do not need missiles, LLAMA."

*Lesson: a language model takes the text it is given for the truth, also about itself.*

## About training

### The tanks rammed each other

Early drivers got points for hits and for getting closer to the enemy. They took that seriously: they drove up until the barrel all but touched the other tank, and then they fired. Two out of three deadly shells had been in the air for less than a tenth of a second.

Three changes fixed it. A hit from far away is worth more. Nobody gets points for coming closer than two cells. And a driver notices a shot only after a third of a second, because against perfect reflexes a shot from far away never hits. After eight minutes of practice with the new points, the typical distance of a hit had gone from 0.67 to 1.23 cells.

*Lesson: a network does what you reward, not what you meant.*

### The duel that never ended

Sometimes the last two tanks stood on both sides of a corner and waited. Each had learned that whoever comes round first gets shot. So nobody came, until time was up.

Two small things ended that. Standing still now costs a little in training. And in the match, the driver doesn't always take its first choice but, very rarely, its second. Before, the tanks waited until the end in one round out of a hundred. Afterwards it was one in five hundred.

*Lesson: two perfect players can be very boring. A pinch of chance helps.*

## About rules

### Everybody attacked, all the time

The game began as a faithful copy of [AZ](https://www.y8.com/games/az), a browser game. The copy worked, and it was dull to watch. Attacking paid, so four tanks drove up to each other and fired. Three out of four hits came from less than two cells away. An open field and faster loading didn't change that. If the shortest way is the best one, four clever tanks will all take it.

So the rules had to make distance pay. Every tank got a strong weapon that has to load. Tanks blow up and take along whoever is too close. And there is an order for keeping away: snipe. The share of hits from under two cells fell from 74 to 21%.

*Lesson: if everybody plays in the same dull way, the players are not the problem. The rules are.*

### The four cowards

In an early test, the three best of 128 random tactics had one rule in common: "If all three enemies are left: hide." Let the others shoot each other, then finish the last one. One such tank among three normal ones won 27% of the rounds, the others 21% each. But when all four do it, nobody comes out. 39% of the rounds ended without a winner, and a round took a minute instead of 20 seconds.

So in practice, a round without a winner now counts as lost for everybody, and the coaches practise against each other's best tactics. If the others are hiding, somebody had better go and get them.

*Lesson: how good a plan is depends on what the others plan.*

### The laser that nobody could escape

A laser hits at once, along its whole line. In the first version it fired without warning, and more than a third of all tanks died by it. No driver can dodge what isn't there yet. Now the line lights up for 0.4 seconds before it burns, and the tank that fires can't turn meanwhile. That was enough: even a driver that had never practised with it lost only 13% of its tanks to lasers.

*Lesson: a weapon is only interesting if there is something you can do about it.*

### The bomb that took over

During training, the drivers found a trick. A bomb doesn't have to hit anybody. It is enough to fly it up to the other tank and burst it there, because at arm's length 24 splinters leave no gap. Within two hours, the tank with the bomb went from 13 to 34% of the wins.

The obvious cure was to let the bomb load for longer. With twice the time it still won 32%. Splinters that fly only half as far? 35%. The one thing that helped was fewer of them. Now there are 12. After more practice, the laser won 19% of the rounds, the gatling 25%, the missile 22% and the bomb 22%.

*Lesson: turn one screw at a time and measure. The obvious one did next to nothing.*

### Sniping was always right

At one point, the scouting report for the coaches said the same thing in every situation: snipe. So QWEN wrote six rules that all ended in "snipe at the closest enemy". That wasn't stupid. The report said so. A tank simply had no reason to ever stop shooting.

Now it has one: while it hides, its strong weapon loads three times as fast. With an empty weapon, hiding wins as often as sniping, and rushing is the worst choice. With a loaded one, rushing is nearly as good as sniping, and hiding is the worst by far.

*Lesson: a choice is only interesting if each answer is right some of the time.*

## About measuring

### The lucky seat

As a test, all four tanks got the same driver and the same orders. Each should have won a quarter of the rounds. After 2,990 rounds, one had won 28% and another one 23%.

The reason was a tie. When two enemies were equally far away, every tank picked the one that came first in the list. So everybody hunted the first tank a little more often than the others. Now the straight-line distance settles a tie, and in the next 6,855 rounds everyone won 25%, give or take half a point.

*Lesson: before you compare players, let identical ones compete. It has to be a draw.*

### Everybody talked at once

At first, all commanders thought at the same time. There were still six of them, and an order took 1 to 2.4 seconds, the first one of a round up to 8. One commander spoke up when half the round was over. A processor doesn't get more done because several models pull at it. Each of them just gets slower.

Now there are four, and they take turns: one thinks, the others wait. An order takes 0.1 to 0.6 seconds. And while the page shows the replay, they already study the next arena, so most of the first orders are ready before the round begins.

*Lesson: a queue can be faster than a crowd.*
