# How Turing Tanks works

You don't need to know anything about AI to read this. The first section takes a minute and is enough to tell a friend what this is. The rest is for when they ask "but how?".

1. [The one-minute version](#the-one-minute-version)
2. [The game](#the-game)
3. [Why every tank has two brains](#why-every-tank-has-two-brains)
4. [The commander: getting an order out of a text](#the-commander-getting-an-order-out-of-a-text)
5. [The driver: what a neural network is](#the-driver-what-a-neural-network-is)
6. [How the driver learned](#how-the-driver-learned)
7. [What went wrong, and what it taught](#what-went-wrong-and-what-it-taught)
8. [How it fits on a laptop](#how-it-fits-on-a-laptop)
9. [What you see on the screen](#what-you-see-on-the-screen)
10. [If somebody asks](#if-somebody-asks)
11. [Glossary](#glossary)
12. [Where to look in the code](#where-to-look-in-the-code)

## The one-minute version

Six tanks hunt each other through a maze. Every tank has two brains.

The **commander** is a language model: the kind of program behind today's chatbots, but small enough that six of them fit on one laptop. It reads a short report about the battle and answers with one order: attack this tank, get that weapon, or hide. An answer takes it a bit less than a second, but the six share the laptop, so each has its turn only every two to three seconds.

In two seconds a shell crosses four and a half cells of the maze. No commander could ever steer out of the way in time. So there is a second brain, the **driver**: a small neural network that looks at the battle ten times a second and presses the keys.

Nobody programmed the driver to aim, to dodge or to shoot off a wall. It began by pressing random keys. It got points when things went well, lost points when they didn't, and practised against itself for over 200 million moves. The rest it worked out on its own.

All six tanks have exactly the same driver. The only difference between them is who gives the orders.

## The game

The rules come from [AZ](https://www.y8.com/games/az), a browser game in which three tanks chase each other through a maze. They were measured from recordings of the original instead of guessed:

- **Driving.** Two cells a second forwards, a little over one in reverse. The gun is fixed to the hull, so to aim you have to turn the whole tank.
- **Walls.** Touch one and you stop dead. There is no sliding along it: back off or turn away first.
- **One shell at a time.** A shell flies only a little faster than a tank drives, bounces off walls like light off a mirror and vanishes after ten seconds. Until it is gone, your gun is empty.
- **A shell has no friends.** If yours comes back off a wall, it gets you too.
- **Winning.** The last tank standing wins, but the round runs on for three more seconds. If the winner is caught by a shell that is still in the air, nobody wins.

Every three seconds or so a crate with a special weapon appears:

| Crate | What it does |
|---|---|
| Laser | A beam that hits at once, bounces included. A dotted line shows where it will go. |
| Gatling gun | Spins up for 0.4 seconds, then fires 15 small, fast bullets in one second. |
| Missile | Flies straight for two seconds, then hunts whoever is nearest by road. That can be the tank that fired it. |
| Bomb | Flies like a shell until you press fire again. Then it bursts into 24 splinters. |

Three things are different from AZ on purpose: six tanks instead of three, a maze of 12 by 7 cells, and crates that come a little more often. The maze is a new one every round.

## Why every tank has two brains

Imagine a shell coming at you from two cells away. It arrives in less than a second.

The commander, though, has its turn only every two to three seconds. By the time it says "left!", there is nothing left to steer.

The first version of this game had no driver. The tanks moved in turns, like pieces on a board, because everybody had to wait for the slowest model. It worked, and it felt nothing like AZ. (It is still in the history of this repository, under the tag `turn-based-version`.)

So the language model got a different job. In a taxi, the passenger says where to go. The driver steers, brakes, and swerves when a dog runs into the road, without asking the passenger first.

<img src="docs/img/two-brains.svg" width="560" alt="The commander, a language model, reads a report of four lines and gives one order every two to three seconds. The driver, a small neural network, gets 220 numbers from the maze and decides about the keys ten times a second. In two seconds there is one order and twenty decisions, while a shell crosses four and a half cells.">

So the commander decides **what** the tank goes for, and the driver decides **how**. An order is a destination, not a remote control. If a shell comes, the driver dodges first. If another enemy rolls in front of the gun on the way, it fires.

And if the first order hasn't come yet, or an order has become pointless because the target is already gone? Then the driver goes for the nearest enemy until the next one arrives.

## The commander: getting an order out of a text

### A machine that guesses how a text goes on

A language model has read an enormous amount of text and learned one thing from it: guessing what comes next. Give it "Once upon a", and it is nearly sure that "time" follows. It writes by guessing one small piece of text after another. Such a piece is called a **token**, and it is often a word or a part of one.

That is all it does. Everything a chatbot can do grows out of it. And it means there is a neat way to get an order out of a language model: hand it a text in which the next word can only be an order.

### The text

Every question begins with the same page: what the job is, three rules, and sixteen worked examples. It starts like this:

```
You command a tank in a maze battle against five other tanks.
Your driver steers, dodges and shoots. You choose what the driver goes for.
Gun loaded, or a weapon in the gun: attack the closest enemy.
Gun empty and a weapon nearby: get that weapon.
Gun empty and no weapon nearby: hide.

Gun: loaded
Closest enemy: QWEN
Other enemies: GEMMA
Weapon nearby: laser
Order: attack QWEN
```

(FALCON gets the same examples in another order. [Why?](#small-models-dont-listen-they-imitate))

After the examples comes the report about the battle as it is right now. This one is from a real match:

```
Gun: empty
Closest enemy: FALCON
Other enemies: none
Weapon nearby: bomb
Order:
```

And there the text stops, in the middle of a line. The model can't help it: it carries on.

### The odds

A language model never has just one next word in mind. It has odds for every word it knows, and the program looks at those. For the report above, LLAMA gave:

| Order | Odds |
|---|---|
| get bomb | 52% |
| hide | 47% |
| attack | 1% |

The likeliest order is the one the driver gets, however close it was. The bars on the cards in the game are exactly these numbers, new for every order.

Reading the odds is quicker than waiting for a written answer, because two tokens are enough: the first settles what to do, the second whom to attack or what to get. And the model never gets the chance to ramble. Now and then FALCON ends its answer without a word. Then its tank keeps its last order until FALCON's next turn.

### Not much of a decision?

True: the report says "Closest enemy: LLAMA", so the distances have been compared already. Models of this size [can't do that themselves](#small-models-dont-listen-they-imitate). What is left is to read four lines and draw the right conclusion, and even that is not a given. Each model got 60 situations it had never seen, many of them traps, such as a weapon nearby although the gun is loaded. On average they gave the order that the rules ask for in 88% of cases, from QWEN (100%) down to GEMMA (82%), give or take ten points. Real matches are easier: in the latest test match, they were right 92% of the time.

Trying out another model means changing one line in `commander.py`.

### Trash talk

When a tank is hit, and when it wins, its commander gets another text to carry on. A sentence to set the scene, a few examples of what tanks say, and then the news: `GEMMA lost. QWEN shot GEMMA off a wall. GEMMA says: "`

Whatever comes next is what you read on the card. Nobody writes these lines. A few that really came up in test matches:

> LLAMA: You may have been big and strong but you're still as fragile as an eggplant.
>
> GEMMA: You are a cheap imitation of an elegant machine, QWEN!
>
> QWEN: I don't know where my bomb is.

And sometimes a very small model loses the thread completely:

> DEEPSEEK: Lattice point... Lattice point! Lattice point! Lattice point!

## The driver: what a neural network is

### Numbers in, keys out

A neural network is a calculation. Numbers go in, numbers come out. What is special about it is that nobody writes the calculation down. It has a great many small adjusting screws, and they get turned, bit by bit, until the numbers that come out are useful.

Ten times a second, the driver gets 220 numbers. They are its senses, and all it knows of the world. Three of them, as an example:

- `0.5` The next wall straight ahead is one and a half cells away.
- `1` My gun is loaded.
- `0.375` If I keep driving forwards, a shell will hit me in 0.3 seconds.

<details>
<summary>All 220 senses</summary>

| What the driver is told | Numbers |
|---|---|
| How far the walls are, in 16 directions | 16 |
| Would I touch a wall if I drove on, backed up, turned left, turned right? | 4 |
| My gun: is it loaded, with what, and how long until my shell is gone? | 8 |
| My bomb: is one out there, is an enemy near it, am I near it? | 3 |
| My order: attack, get something, or hide | 3 |
| The road to where the order sends me | 3 |
| Each of the five enemies: where it is, where it points, how it moves, how far it is by road, whether I can see it, whether it is loaded and with what, whether it is aiming at me | 5 × 16 |
| The five most dangerous things in the air: where, how fast, how close they will come and when | 5 × 9 |
| If I fired now, or after turning a little: would it hit someone, would it come back at me? | 7 × 3 |
| Nine ways to hold the keys, and how long I would survive each | 9 |
| The nearest crate: where it is and what is in it | 7 |
| Is a missile after me? | 3 |
| What I just did with the keys | 2 |
| All the way round: in which directions would a shot reach somebody, bounces included? | 16 |

</details>

The driver doesn't see the picture you see. The game does a lot of calculating for it, such as where every shell will be in a moment. What to make of these numbers is left to the network. Nobody tells it that `0.375` is bad news.

### One neuron

<img src="docs/img/neuron.svg" width="560" alt="One neuron with three inputs. A shell is coming, 0.9, times its weight 2. A wall is behind me, 0.5, times minus 1. My gun is loaded, 1, times 0.2. The neuron adds up 1.8 minus 0.5 plus 0.2, which makes 1.5, and squashes that to 0.9.">

A neuron is a tiny adding machine. It takes some numbers, multiplies each one by a **weight**, adds everything up, and squashes the sum so that it ends up between −1 and 1.

The weight says how much an input counts. A big weight means "this matters". A weight below zero means "this speaks against it". A weight of zero means "I don't care". The neuron in the picture has an opinion, something like "back up, now!". A shell on its way speaks for that. A wall behind the tank speaks against it. Whether the gun is loaded hardly matters.

The numbers in the picture are made up to be easy. In the real driver, a neuron has 220 lines coming in, and nobody chose what it should stand for.

### All of them

<img src="docs/img/network.svg" width="560" alt="The whole driver. At the top the 220 senses, below them two rows of 256 neurons, at the bottom ten answers in three groups: forward or back, left or right, fire or not. The lines are the strongest signals behind the keys it is pressing.">

Every small square is one number: bright when it is above zero, sand-coloured when it is below. The lines are the strongest signals behind the keys. The game shows this live, in the dark strip below the arena.

256 of these neurons look at the 220 senses. Another 256 look at the results of the first row. Ten outputs look at the second row. Everything is connected to everything in the row before, which makes 220 × 256 + 256 × 256 + 256 × 10 lines, and every line has a weight of its own. Add one more number per neuron, a kind of head start, and you get **124,938 numbers**.

That is the whole driver. It takes up half a megabyte, less than a photo on your phone.

The ten outputs form three groups, and in each group the highest one gets its way:

- forward, back, or neither
- left, right, a tap to the left, a tap to the right, or straight on
- fire, or don't

A tap turns the tank by 8 degrees instead of 25. That is what aiming takes.

A language model is a neural network too, by the way, only a far bigger one of a different build. The smallest commander, FALCON, has 521 million weights. That is four thousand times as many as the driver has.

## How the driver learned

A new driver starts with random weights, and that is how it drives. In the first 100,000 moves, four out of five tanks that die have shot themselves, and a round is over after five seconds.

What comes next is called **reinforcement learning**. It works the way you teach a dog: no explanations, only treats. The same thing happens over and over:

1. The network plays. 256 games at the same time, with six tanks in each.
2. Points are given for what happened.
3. For every single move the program checks: did things go better after it than expected, or worse?
4. All weights are nudged a tiny bit, so that the moves that turned out well become a little more likely and the others a little less.
5. Back to step 1.

One nudge changes next to nothing. Tens of thousands of them make a driver.

### The points

| What happens | Points |
|---|---|
| You are the last one standing | +1 |
| You get killed | −1 |
| ... by your own shot, or when your order was to hide | −1.5 |
| You get someone | +0.2 at arm's length, up to +1.5 from two cells away or more |
| ... after one or two bounces | counts as 0.4 cells farther away per bounce |
| ... and it was the one you were told to attack | half as much again |
| You reach the crate you were sent for | +0.5 (any other crate: +0.1) |
| Every cell you get closer to where your order sends you (to an enemy only until you are two cells away) | +0.12 |
| Your order is to hide, and the nearest enemy is one cell farther away | +0.12 |
| Time runs out and more than one tank is left | −0.5 |
| Touching a wall, standing still, jerking at the keys, pressing fire | a tiny minus, 0.01 or 0.015 each time |

Everything you see the drivers do comes out of this table. "Dodge" isn't in it, and neither is "aim". Staying alive pays, so it learned to dodge. Hitting pays, so it learned to aim. Hitting around a corner pays a little more, so it learned to use the walls.

### Its own opponent

Whom does it practise against? Itself. All six tanks are driven by the same network, so the opposition gets better exactly as fast as it does.

That has a catch: a network that only plays its newest self can forget how to beat simple tricks. So in a quarter of the games, three of the six tanks are driven by an older copy. And half of the time the network is shown its own moves in a mirror. What works to the left works to the right as well, so every round teaches it twice as much.

There are no language models in training. They would be far too slow. The orders are drawn at random, and the driver learns to follow whatever it is told.

### How much practice

One move is a tenth of a second at the keys. 203 million moves are 234 days of driving without a break. The laptop got through that in about five hours, because it plays 256 games at once and doesn't have to draw any of them.

After 121 million moves, the game grew from four tanks to six. The driver didn't have to start all over. It got a bigger brain: more senses and more neurons, connected with weights of zero. Zero means "I don't care", so on its first day the bigger network drove exactly like the small one. Then it learned to use its new parts.

### Go back in time

<img src="docs/img/learning.svg" width="560" alt="How good the driver was after how much practice: from 0 points with random keys to 600 after 10 million moves and 850 after 203 million">

The points are counted as in chess: with 100 more you win 64% of the rounds that somebody wins, with 400 more 91%. The start is steep. After 10 million moves, less than half an hour of training, a driver has 600 points. For the next 250, the real one needed another 190 million moves.

The dip in the middle is the time when the tanks [rammed each other](#the-tanks-rammed-each-other). The leap after it came with the new points.

You can watch this happen: the time machine in the game puts drivers with less practice into all six tanks, from none at all to ten million moves. The orders stay as good as ever. The driving does not.

These stages belong to a second driver that started from zero with six tanks, because the first one grew up in the smaller game.

## What went wrong, and what it taught

Most of the work was seeing something odd and finding out why. Six examples.

### The tanks rammed each other

Early drivers were rewarded for kills and for getting closer to the enemy. They took that seriously. They drove up until the barrel all but touched the other tank, and then they fired. Two out of three deadly shells had been in the air for less than a tenth of a second.

Three changes fixed it. A kill from far away is worth more. Nobody gets points for coming closer than two cells. And a driver notices somebody else's shot only after a third of a second, about as long as a person needs, because against perfect reflexes a shot from far away never hits. After eight minutes of practice with the new points, the typical distance at the kill had gone from 0.67 cells to 1.23.

*Lesson: a network does what you reward, not what you meant.*

### The lucky seat

As a test, all four tanks of that time got the same driver and the same orders. Everyone should have won a quarter of the rounds. After 2,990 rounds, DEEPSEEK had won 28% of them and QWEN 23%.

The reason was a tie. When two enemies were equally far away, every tank picked the one that came first in the list, and the list began with QWEN and ended with DEEPSEEK. Everybody was hunting QWEN a little more than the others. Now the straight-line distance settles a tie. In the next 6,855 rounds, everyone won 25%, give or take half a point.

*Lesson: before you compare players, let identical ones compete. It has to be a draw.*

### Small models don't listen, they imitate

At first the models got a list of all enemies and weapons with their distances, and clear instructions on how to choose. In a test with about 40 real situations each, the four models of that time gave the right order in only 16 to 29% of the cases. QWEN said "hide" every single time. The other three wanted a weapon in two cases out of three, though it was hardly ever right. Finding the smallest number in a list was too much for them.

So the program now does the comparing and hands over finished roles, "Closest enemy" and "Weapon nearby". The chat became a text to carry on. The examples became the real teachers, and they matter more than one would like: sets of examples that look equally good to a person made the difference between 79% and 91%.

Even their order seems to count. With the same sixteen in another order, FALCON was right in 83% of 60 new situations instead of 73%. Some of that may be luck, but it now has an order of its own. With GEMMA, 14 orders gained nothing.

*Lesson: with small models, show, don't tell. And measure, because you can't see which examples are good.*

### DEEPSEEK repeated itself

DEEPSEEK had found a favourite line. In one test it said "Real tanks do not need a laser" six times out of sixteen, even after it had been hit by a bomb.

The line was ours. For each occasion there were just two examples spoken by a tank called DEEPSEEK, and the model stuck to what it had supposedly said before. With more of them it even began to invent: "Real tanks do not need missiles, LLAMA." It still likes to quote itself, but no longer the same line every time.

*Lesson: a language model takes the text it is given for the truth, also about itself.*

### Everybody talked at once

At first all six commanders thought at the same time. In their first real match an order took 1 to 2.4 seconds, depending on the model, and the first one of a round 3 to 8. FALCON spoke up when half the round was over.

Four processor cores don't get more done because six models pull at them. Everyone just gets slower. So now they take turns: one thinks, the others wait.

FALCON also held up the queue. It is built differently from the others and can only read on from a place where it has stopped once. So it read the whole introduction again before every line of trash talk, 4.7 seconds each time. Now it gets to read the introduction on its own first, and a line takes one second. All six do that right after waking up. When they left it until they had something to say, the others were still waiting for their turn when the next round began.

Together that brought an order down to between 0.3 and 0.55 seconds, depending on the model. With the game on the screen it is more like 0.5 to 0.9, because drawing needs the processor too. And while you watch the replay, the commanders already study the next maze, so most of the first orders are ready before the round begins.

*Lesson: a queue can be faster than a crowd.*

### The duel that never ended

Sometimes the last two tanks stood on both sides of a corner and waited. Each had learned that whoever comes round first gets shot. So nobody came, until time was up.

Two small things ended that. Standing still now costs a little in training. And in the game, the driver doesn't always take its first choice but, very rarely, its second. In one round out of a hundred the tanks waited until the end before that. Now it is one in five hundred.

*Lesson: two perfect players can be very boring. A pinch of chance helps.*

## How it fits on a laptop

All of this runs, and was trained, on one laptop with four processor cores, 16 GB of memory and no graphics card worth mentioning. What makes that possible:

- **Small models, packed tightly.** The six have between 0.5 and 1.8 billion weights each. Most of these are stored in 4 bits instead of 16, which costs a little precision and saves two thirds of the space. All six together take 4.3 GB on the disk and 5.7 GB of memory.
- **The long page is read only once.** The rules and examples are the same for every question. [Ollama](https://ollama.com), the program that runs the models, remembers how far it had read, so an order only costs the five new lines.
- **The game comes first.** Windows gives the models less priority than the game and the picture. If the processor is busy, an order comes a little later, but nothing stutters.
- **Compiled rules.** At its first start the game turns its rules from slow Python into fast machine code. That is what the half minute of waiting is for.

The internet is needed once, to download the models. After that you can pull the plug.

## What you see on the screen

- **The cards** left and right of the arena, one per tank: its order, the odds, how long the answer took, wins and kills. Click a card to follow that tank.
- **X-ray** (`X`): the dotted road to where the order sends the tank, the line a shot would take right now, small arrows for every direction in which one would reach somebody, and, when a shell is coming, the nine ways out it is weighing. A way that ends in a square is safe. A way that ends in a cross is not.
- **The dark strip**: on the left the very text the commander is reading, on the right the network at work.
- **The replay**: after a round, the last kill once more in slow motion, while the commanders study the next maze.
- **The start**: six tanks standing still for 1.5 seconds, or for up to 4 if an order is still missing.
- **Drive** (`Enter`): take the wheel of the tank you are following, with `W` `A` `S` `D` or the arrow keys and the space bar. Its language model now gives its orders to you, in big letters on the floor, and beside your keys you see what the network would have pressed. `Enter` or `Esc` hands the wheel back.
- **The time machine**: drivers with less practice, [as above](#go-back-in-time).
- **Sound** (`M`), **full screen** (`F`) and **pause** (`P`).

## If somebody asks

**"So it's a chatbot playing a video game?"**
Half of it. The language model decides what to go for. The driving, dodging and shooting is done by a second, much smaller network that was trained for exactly this game.

**"What was trained here?"**
The driver, from random numbers, on the laptop. The six language models were not trained. They are used as published, and the work was in finding out how to talk to them.

**"Which model is the best?"**
This game can't tell you. A round depends a lot on luck, and the rules are the same for all. What you can see is how sure each one is, how fast, and how often it gets the rules right.

**"Does it learn while I watch?"**
No. The training is finished. The network stays as it is while you watch, and the commanders remember nothing from one order to the next.

**"How do you know that it learned, and wasn't just programmed?"**
Use the time machine. It is the same program at every stage. Only the 124,938 numbers are different.

**"Is the driver cheating?"**
It gets help. The game calculates for it where shells are going to fly. In return it is given the reaction time of a person, and its shells obey the same rules as everybody's.

## Glossary

| Word | What it means here |
|---|---|
| **Language model** | A program that has learned to guess how a text goes on. The commanders. |
| **Token** | A small piece of text, often a word or part of one. Language models read and write in tokens. |
| **Neural network** | A calculation with a great many adjustable numbers, found by training instead of being written by a person. The driver is one, and so is every language model. |
| **Neuron** | One small step of that calculation: multiply, add up, squash. |
| **Weight** | One of the adjustable numbers. It says how much an input counts. |
| **Training** | Turning the weights, bit by bit, until the results are good. |
| **Reinforcement learning** | Training by trial and error, with points instead of explanations. |
| **PPO** | The recipe for step 4, the nudging: keep every nudge small, so that one lucky game can't ruin what the network already knows. Short for "proximal policy optimization". |
| **Self-play** | Practising against yourself. |
| **0.6B, 1B, 1.5B** | Roughly how many billion weights a language model has. |
| **Bank shot** | A shot that reaches its target off a wall. |
| **Own goal** | Being killed by your own shot. |
| **Cell** | One square of the maze. All distances and speeds are measured in cells. |

## Where to look in the code

| If you want to see ... | look at |
|---|---|
| the rules: driving, walls, shells, weapons | `tick()` in [sim.py](sim.py) |
| the 220 senses | `observe()` in [sim.py](sim.py) |
| the points | `advance()` and `progress()` in [sim.py](sim.py) |
| the training loop | `main()` in [train.py](train.py) |
| what the commanders are told | `RULES`, `EXAMPLES` and `look()` in [commander.py](commander.py) |
| how an order is read from the odds | `ask()` and `likely()` in [commander.py](commander.py) |
| the trash talk | `LINES` and `react()` in [commander.py](commander.py) |
| a match from start to end | `play_round()` in [server.py](server.py) |
| the driver at work, in a few lines | `Driver` in [server.py](server.py) |
| proof that the rules are kept | [check.py](check.py) |
