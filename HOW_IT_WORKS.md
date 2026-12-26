# How Turing Tanks works

Turing Tanks is a tank game that plays itself: four language models fight each other in an arena, live, on one laptop. This document explains how that works: the game, the language models that give the orders, the neural network that drives the tanks, how it learned to, and the software around it all.

You don't need to know anything about machine learning. Every term is explained where it first comes up, and again in the [glossary](#glossary). Details for specialists are folded away, so you can open or skip them.

Two more pages take over where this one stops: [LESSONS.md](LESSONS.md) tells what went wrong on the way and what it taught, and [CONTRIBUTING.md](CONTRIBUTING.md) is for people who want to change the code.

1. [The idea](#the-idea)
2. [The game](#the-game)
3. [One order, from start to finish](#one-order-from-start-to-finish)
4. [The coach](#the-coach)
5. [The commander](#the-commander)
6. [The driver](#the-driver)
7. [How the driver learned](#how-the-driver-learned)
8. [Results](#results)
9. [The software](#the-software)
10. [What the screen shows](#what-the-screen-shows)
11. [Questions](#questions)
12. [Glossary](#glossary)
13. [Where to find it in the code](#where-to-find-it-in-the-code)

## The idea

A **language model** is the kind of program behind today's chatbots. It has read an enormous amount of text and is good with words, but it is not quick. On a laptop, even a small one needs between 0.1 and 0.6 seconds to read a few lines and answer with a single word. When four of them share one processor, each has its turn only about every two seconds.

In those two seconds, a shell in this game crosses four and a half cells, almost half the arena. No language model could steer a tank out of its way in time. So how can language models play a game like this?

The way a football team does. The coach writes the plays before the game. On the field, somebody looks at what is going on and calls the play that fits. And the legs run without being told how to run. Every tank has a team of three like that:

| | What it is | When it works | What it decides |
|---|---|---|---|
| **Coach** | a big language model with 3 to 8 billion weights | before the match, about two minutes per answer | the tactics: two to six rules, such as "If my weapon is the laser: snipe at the closest enemy" |
| **Commander** | a small language model of the same family, 0.75 to 1.8 billion weights | during the match, about every two seconds | which of these rules counts right now |
| **Driver** | a tiny neural network with 370,186 weights | during the match, ten times a second | the keys: drive, turn, dodge, aim, fire |

**Weights** are the adjustable numbers that a model is made of. Roughly speaking, more of them make it more capable and slower.

<img src="docs/img/team.svg" width="560" alt="Coach, commander and driver of one tank. The coach, a big language model, writes the rules before the match and tries them out in hundreds of practice rounds. The commander, a small language model, reads a few lines of text and says which rule counts now. The driver, a small neural network, gets 199 numbers from the arena and decides about the keys ten times a second. In two seconds a shell crosses four and a half cells.">

There are four tanks, and each belongs to one family of language models: QWEN (by Alibaba), GEMMA (by Google), LLAMA (by Meta) and DEEPSEEK (by the company of that name). The language models are used as published. Nobody trained them for this game.

The driver was trained for it, from random numbers, and all four tanks have the same one. That is on purpose. If one team wins more often than another, the reason must be its language models: how good the rules of the coach are, and how reliably the commander applies them.

**What came out of it, in short:**

- Language models this small can play a real-time game, as long as they decide about plans and not about keys.
- QWEN's team is the best one, by a small margin. It won 24.7% of 57,330 test rounds. ([Results](#results))
- The coaches understand a little about the game. Their tactics won 21.5% of the practice rounds on average, random ones 15.5%. But the best of nine random ones is as good as the best ones of most coaches. ([Better than chance?](#better-than-chance))
- Most of the work was finding out why something odd happened. ([Lessons](LESSONS.md))

## The game

The starting point was [AZ](https://www.y8.com/games/az), a browser game in which tanks chase each other through a maze. How its tanks drive and how its shells bounce was measured from recordings, and that part is still the same:

- **Driving.** Two cells a second forwards, a little over one in reverse. The gun is fixed to the hull, so to aim, the whole tank has to turn.
- **Walls.** Touch one and the tank stops dead. There is no sliding along it. It has to back off or turn away first.
- **Shells.** They are only a little faster than a tank, bounce off walls like light off a mirror and vanish after ten seconds. They also destroy the tank that fired them.
- **Winning.** The last tank standing wins, but the round goes on for three more seconds. If a shell that is still in the air catches the winner, nobody wins. The same goes if two or more are left after 75 seconds.

A faithful copy of AZ [was dull to watch](LESSONS.md#everybody-attacked-all-the-time) once computers played it. So these rules were added:

- **Three arenas in turn.** The first round is in an open field of 10 by 6 cells, the second one between a few walls, the third one in a maze. Then it starts over, with the walls in other places.
- **A shell a second** for every tank, for as long as it likes.
- **One strong weapon each.** It fires once and then has to load again. All four tanks have different ones, and every round deals them out anew.
- **Hiding pays.** While a tank hides, it may not open fire, but its strong weapon loads three times as fast.
- **Tanks blow up.** Whoever is within a cell and a half of a destroyed tank goes with it, unless there is a wall in between. One blast can set off the next.

![The three arenas side by side: an open field, a few walls, and a maze.](docs/img/arenas.png)

![The four strong weapons. A laser lights up its line across the arena, a gatling sprays a stream of bullets, a missile trails smoke on its way to somebody, and a bomb bursts into twelve splinters.](docs/img/weapons.png)

| Weapon | Loads in | What it does |
|---|---|---|
| Laser | 12 s | Lights up its line for 0.4 seconds, and until then its tank cannot turn. Then it hits everything on that line at once, bounces included. |
| Gatling | 5 s | Spins up for 0.4 seconds, then fires 15 small, fast bullets in one second. |
| Missile | 4 s | Flies straight for two seconds, then hunts whoever is nearest by road. That can be the tank that fired it. |
| Bomb | 12 s | Flies like a shell until its tank fires again. Then it bursts into 12 splinters. |

## One order, from start to finish

This happened in round 8 of the [recorded match](https://roeliig.github.io/turing-tanks/), 16 seconds in. GEMMA's bomb is loaded, and QWEN is close by.

| Time | What happens |
|---|---|
| 0.0 s | It is the turn of GEMMA's **commander**. The game describes the situation to it in three lines: *My bomb: loaded. Closest enemy: QWEN, near, weapon empty. Enemies left: 2.* |
| 0.3 s | The commander answers with a number, **2**, and is 96% sure of it. Rule 2 of its coach says: "If my weapon is loaded and the closest enemy is near: rush the closest enemy." So the order is: *rush QWEN*. |
| 0.4 s | The **driver** takes over. It heads for QWEN and from now on decides about the keys ten times a second. |
| 1.6 s | It is 1.1 cells away from QWEN and fires the bomb. Then it goes into reverse at once. A bursting bomb hits everybody who is close, its owner too. |
| 2.2 s | It has backed off to 2.7 cells and fires again. The bomb bursts into twelve splinters. |
| 2.5 s | One of them hits QWEN. At the same moment the commander's next order arrives. The bomb is empty now, so another rule counts: *hide*. |
| 3.3 s | QWEN's commander has the last word: "It is better to have your own home than others." |

All that the commander did was to pick a number. The coach had written the sentence behind that number long before the match. The way there, the moment to fire, the retreat and the second shot were up to the driver. The next sections look at the three of them one by one.

## The coach

### What it reads

The coach gets one page of text about the game and its job. It sees no picture and no example. This is part of the page:

```
You are the coach of a robot tank. It fights against three other tanks. All four fight each other,
and the last tank standing wins the round. If two or more are left after 75 seconds, nobody wins.

- Every tank fires plain shells, one a second. Shells bounce off the walls. They also destroy the
  tank that fired them.
- A tank that is destroyed explodes and destroys everybody within 1.5 cells.
- Your tank has a trained driver. It aims, shoots and dodges on its own, but it does not shoot while
  the order is to hide.

You write the tactics: two to six rules, with at least two different orders. Every two to three
seconds your tank gets a new order. The rules are read from top to bottom, and only the first one
that fits counts.
```

### What it can write

A rule is made of one or two conditions and an order. There are twelve conditions, such as "my weapon is empty", "the closest enemy is near" or "my weapon is the laser", and three orders:

- **rush** the closest enemy: drive up to it and shoot
- **snipe** at the closest enemy: stay three to four cells away and shoot
- **hide**: get as far away from everybody as possible, without shooting

Anything else is impossible, because a language model writes [one small piece of text at a time](#turning-a-text-into-an-order), and at every step the program only allows the pieces that still lead to a proper rule.

<details>
<summary>How many different tactics are there?</summary>

One or two of twelve conditions and one of three orders make 234 different rules, and a rule that always counts makes three more. That gives 237 × 237 = 56,169 ways to write two rules in a row, and more than 177 million million ways to write six. Trying them all is not an option. It takes an idea, or luck.

</details>

### Practice

New tactics are tested in about 600 rounds of the real game, without a picture and many times faster. The opponents are a few simple sparring partners and the best tactics of the other coaches so far. Before the coach writes its next tactics, it reads two things.

The first is a **scouting report**. In thousands of rounds, tanks have tried out every order in every situation, and the report says in plain sentences what worked: "If my weapon is the missile, the best is: snipe at the closest enemy (won 27% of the rounds). Second best: rush the closest enemy (16%). Worst: hide (5%)."

The second is **how its own best tactics did**, rule by rule. This is from the last one for DEEPSEEK:

```
won 26.4% of the rounds
1. If my weapon is empty and the closest enemy is near: hide.
   (in force 18% of the time: destroys 3.0 tanks a minute, is destroyed 3.1 times a minute)
2. If my weapon is loaded and the closest enemy is near: rush the closest enemy.
   (in force 12% of the time: destroys 5.0 tanks a minute, is destroyed 5.6 times a minute)
3. If only one enemy is left and my weapon is loaded: snipe at the closest enemy.
   (in force 14% of the time: destroys 1.8 tanks a minute, is destroyed 2.0 times a minute)
...
```

Then it writes one sentence about what it noticed, one about its idea, and new rules. After three sessions with three tries each, the best tactics of every coach went into the match. The language models themselves do not change in all this. A coach only learns in the sense that it reads its results before it writes the next page.

### The tactics of the match

| QWEN | GEMMA |
|---|---|
| 1. If only one enemy is left and my weapon is loaded: rush the closest enemy.<br>2. If all three enemies are left and my weapon is loaded: snipe at the closest enemy.<br>3. If the closest enemy is near: hide.<br>4. Otherwise: snipe at the closest enemy. | 1. If my weapon is the missile and the closest enemy is near: snipe at the closest enemy.<br>2. If my weapon is loaded and the closest enemy is near: rush the closest enemy.<br>3. If the weapon of the closest enemy is empty and my weapon is loaded: snipe at the closest enemy.<br>4. If my weapon is empty and the closest enemy is near: hide.<br>5. If all three enemies are left and my weapon is empty: hide.<br>6. Otherwise: rush the closest enemy. |

| LLAMA | DEEPSEEK |
|---|---|
| 1. If the closest enemy is far and my weapon is the laser: snipe at the closest enemy.<br>2. If my weapon is empty and the closest enemy is near: hide.<br>3. If the closest enemy is near and my weapon is loaded: snipe at the closest enemy.<br>4. Otherwise: rush the closest enemy. | 1. If my weapon is empty and the closest enemy is near: hide.<br>2. If my weapon is loaded and the closest enemy is near: rush the closest enemy.<br>3. If only one enemy is left and my weapon is loaded: snipe at the closest enemy.<br>4. If all three enemies are left and my weapon is loaded: snipe at the closest enemy.<br>5. If my weapon is empty and the weapon of the closest enemy is empty: hide.<br>6. Otherwise: rush the closest enemy. |

They don't play alike. QWEN is the careful one: it shoots from afar and pulls back as soon as somebody comes near. GEMMA attacks when its own weapon is loaded, and shoots from afar while the enemy's is empty. LLAMA is the bold one: it drives up to the enemy, unless it has the laser. DEEPSEEK hits and runs: it attacks with a loaded weapon and hides with an empty one.

### Better than chance?

Anybody can write rules. So there is a fifth coach, and it rolls dice. It gets as many tries as the others, and its tactics go through the same practice. A coach that cannot beat the dice has not understood anything.

On average, the coaches clearly do. The 35 sets of tactics that they wrote won 21.5% of their practice rounds, the nine random ones 15.5%.

But only the best tactics of each go into the match, and there the dice nearly catch up. In about 7,000 new rounds each, give or take one point:

| The best tactics of | Rounds won |
|---|---|
| QWEN | 24.3% |
| DEEPSEEK | 22.9% |
| the dice | 22.9% |
| GEMMA | 22.7% |
| LLAMA | 22.0% |

So the coaches understand something about this game, but not much. Nine lucky rolls are nearly as good. That is because practice does most of the work: whoever tries a few things and keeps the best one gets far without understanding anything. [The driver learned](#how-the-driver-learned) in much the same way.

## The commander

### Turning a text into an order

A language model does one thing: it guesses how a text goes on. Give it "Once upon a", and it is nearly sure that "time" comes next. It writes by guessing one small piece of text after another. Such a piece is called a **token**, and it is often a word or a part of one. Everything a chatbot can do grows out of that.

So the way to get an order out of a language model is to hand it a text that can only go on with an order. Every question to a commander begins with the same page: its job, the rules of its coach, and 24 solved examples. GEMMA's starts like this:

```
You command a tank in a maze battle against three other tanks. Your driver steers, dodges and
shoots. You choose what the driver goes for.
These are the rules of your coach. The first one that fits counts.
1. If my weapon is the missile and the closest enemy is near: snipe at the closest enemy.
2. If my weapon is loaded and the closest enemy is near: rush the closest enemy.
...
6. Otherwise: rush the closest enemy.

My laser: empty
Closest enemy: DEEPSEEK, far, weapon empty
Enemies left: 3
Rule #5: hide

My bomb: empty
Closest enemy: DEEPSEEK, near, weapon empty
Enemies left: 2
Rule #4: hide
...
```

After the examples comes the report about the battle as it is right now. It only has the lines that these rules ask about. In the [example above](#one-order-from-start-to-finish) it was:

```
My bomb: loaded
Closest enemy: QWEN, near, weapon empty
Enemies left: 2
Rule #
```

There the text stops, in the middle of a line. What comes next is a number.

### Reading the odds

The program does not wait for the model to write it down. A language model has odds for every token it knows, and the program reads the odds of the numbers. In the example:

| The next token | What it means | Odds |
|---|---|---|
| **2** | rush QWEN | 96% |
| **4** | hide | 2% |
| **1** | snipe at QWEN | 1% |
| **3**, **5** or **6** | something else | 1% |

These are the bars on the cards in the game, new for every order. It is not always this clear. In the same match, LLAMA once gave 38% to the right rule and 34% to a wrong one.

Reading the odds has two advantages. A single token is enough, so the answer comes fast. And the model never gets the chance to ramble.

### Favourite numbers

The odds need one correction. Small models have favourite numbers, like people who are asked for one between 1 and 10. In a test, GEMMA answered "3" in three out of four situations, although rule 3 was right in only one out of six. It did what its coach wanted in only 40% of all situations.

Its odds knew more than its answer. When rule 2 was right, the odds of the 2 did go up. They just could not catch up with the 3. So every number has a factor that its odds are multiplied by, and a search finds the factors with which most orders are right. Neither the text nor the model has changed, but GEMMA went from 40% to 76%. The odds in the table above are already corrected.

### Does it follow its coach?

Not always. It is a very small model, and drawing the right conclusion from three lines is real work for it. After its practice, every commander was asked about all the situations that came up in 900 rounds:

| Commander | Does what its coach wants | Different situations to tell apart |
|---|---|---|
| LLAMA | 98% | 48 |
| QWEN | 89% | 144 |
| GEMMA | 76% | 288 |
| DEEPSEEK | 70% | 288 |

This is part of the contest, because good tactics are worth little when nobody follows them. In the game, a card says so whenever its commander wants something else than its coach.

And if the first order of a round is not there yet, or an order has become pointless because its target is already gone? Then the driver goes for the nearest enemy until the next one arrives.

### Trash talk

When a tank is hit, and when it wins, its commander gets another text to carry on: a sentence to set the scene, a few examples of what tanks say, and then the news.

```
GEMMA lost. QWEN shot GEMMA off a wall. GEMMA says: "
```

What the model writes next is what you read on its card. Nobody writes these lines. The program only cuts off half a sentence at the end, and lets the model try again when a line is too short or was said a moment ago. From test matches:

> **QWEN**, after shooting itself: "I know the problem is there but I don't know how to fix it."
>
> **LLAMA**, after running into its own bullets: "I'm on target now... of your ego!"
>
> **GEMMA**, gunned down by LLAMA: "You are just another dead tank trying to make this game."
>
> **LLAMA**, caught by a missile: "You will be sleeping with an empty stomach soon."

Now and then, a very small model loses the thread completely:

> **DEEPSEEK**: "Lattice point... Lattice point! Lattice point! Lattice point!"

## The driver

### Numbers in, keys out

The driver is a **neural network**: a calculation with a great many adjustable numbers in it. Numbers go in, numbers come out. Nobody writes such a calculation down. It starts with random numbers, and they are adjusted bit by bit until the results are useful.

Ten times a second, the driver gets 199 numbers. They are its senses, and all it knows of the world. Three of them, as an example:

- `0.5` The next wall straight ahead is one and a half cells away.
- `1` My gun is loaded.
- `0.375` If I keep driving forwards, a shell will hit me in 0.3 seconds.

Nobody tells the driver that `0.375` is bad news. The game does work out a lot for it, such as where every shell will be in a moment. But what to make of all these numbers is up to the network.

<details>
<summary>All 199 senses</summary>

| What the driver is told | Numbers |
|---|---|
| How far the walls are, in 16 directions | 16 |
| Would I touch a wall if I drove on, backed up, turned left, turned right? | 4 |
| My gun: may I fire, with what, and how long until the next shell? | 8 |
| My bomb: is one out there, is an enemy near it, am I near it? | 3 |
| My order: rush, snipe or hide | 3 |
| The road to where the order sends me | 3 |
| Each of the three enemies: where it is, where it points, how it moves, how far it is by road, whether I can see it, whether it is loaded and with what, how far its weapon has loaded, how soon its gun could point at me | 3 × 17 |
| The five most dangerous things in the air: where, how fast, how close they will come and when | 5 × 9 |
| If I fired now, or after turning a little: would it hit someone, would it come back at me? | 7 × 3 |
| Nine ways to hold the keys, and how long I would survive each: in the next 0.8 seconds, and in the 0.7 after that | 2 × 9 |
| My own strong weapon: which one it is and how far it has loaded | 5 |
| How close I am to a tank that might blow up | 1 |
| Is a missile after me? | 3 |
| What I just did with the keys | 2 |
| All the way round: in which directions would a shot reach somebody, bounces included? | 16 |

</details>

### One neuron

<img src="docs/img/neuron.svg" width="560" alt="One neuron with three inputs. A shell is coming, 0.9, times its weight 2. A wall is behind me, 0.5, times minus 1. My gun is loaded, 1, times 0.2. The neuron adds up 1.8 minus 0.5 plus 0.2, which makes 1.5, and squashes that to 0.9.">

A network is made of **neurons**, and a neuron is a tiny adding machine. It takes some numbers, multiplies each one by a weight, adds everything up, and squashes the sum so that it ends up between −1 and 1.

The weight says how much an input counts. A big weight means "this matters", a weight below zero "this speaks against it", and zero "I don't care". The neuron in the picture has an opinion, something like "back up, now!". A shell on its way speaks for that. A wall behind the tank speaks against it. Whether the gun is loaded hardly matters.

The numbers in the picture are made up to be easy. In the real driver, a neuron of the first row has 199 lines coming in, and nobody chose what it should stand for.

### All of them

<img src="docs/img/network.svg" width="560" alt="The whole driver. At the top the 199 senses, below them two rows of 512 neurons, at the bottom ten answers in three groups: forward or back, left or right, fire or not. The lines are the strongest signals behind the keys it is pressing.">

This is the whole driver. Every small square is one number, bright above zero and sand-coloured below. The lines are the strongest signals behind the keys it is pressing. The game shows this live, in the dark strip below the arena.

512 neurons look at the 199 senses. Another 512 look at the results of the first row, and ten outputs look at the second row. Everything is connected to everything in the row before, and every connection has a weight of its own. Together with one more number per neuron, a kind of head start, that makes **370,186 numbers**, or one and a half megabytes. The ten outputs form three groups, and in each group the highest one gets its way:

- forward, back, or neither
- left, right, a tap to the left, a tap to the right, or straight on
- fire, or don't

A tap turns the tank by 8 degrees instead of 25. That is what aiming takes.

Language models are neural networks too, only far bigger and built differently. The smallest commander, QWEN, has about 750 million weights, two thousand times as many as the driver.

### What it may decide, and what not

If a shell comes, the driver dodges first, whatever the order says. If another enemy rolls in front of its gun on the way, it fires. There is just one thing it may not do on its own: open fire while its order is to hide. Without this limit, the tactics would hardly matter.

It also has the reaction time of a person. It notices somebody else's shot only after a third of a second.

## How the driver learned

### Points instead of instructions

A new driver starts with random weights, and that is how it drives. In its first moves, two out of three tanks that are destroyed have shot themselves.

What comes next is called **reinforcement learning**. It works the way you teach a dog: no explanations, only treats. The same thing happens over and over:

1. The network plays 256 games at the same time, with four tanks in each.
2. Points are given for what happened.
3. For every single move, the program checks whether things went better after it than expected, or worse.
4. All weights are nudged a tiny bit, so that moves that turned out well become a little more likely, and the others a little less.
5. Back to step 1.

One nudge changes next to nothing. Tens of thousands of them make a driver.

| What happens | Points |
|---|---|
| You are the last one standing | +1.5 |
| You are destroyed | −1.5 |
| ... when your order was to hide | −2 |
| ... by your own shot | −2.5 |
| You destroy someone | +0.2 at arm's length, up to +1.5 from two cells away or more |
| ... after one or two bounces | 0.3 more per bounce |
| ... and it was the one you were told to attack | half as much again |
| Your order is to rush, and you get one cell closer (only until you are two cells away) | +0.12 |
| Your order is to snipe, and you get one cell closer to the right distance, three and a half cells | +0.12 |
| Your order is to hide, and the nearest enemy is one cell farther away | +0.12 |
| You drive into a shot although there was a better way out | up to −0.1 each time |
| Time runs out and more than one tank is left | −0.5 |
| Touching a wall, standing still, jerking at the keys, firing a shell | a tiny minus, 0.01 or 0.015 each time |

Everything the drivers do comes out of this table. "Aim" is not in it. Hitting pays, so the driver learned to aim. Hitting around a corner pays a little more, so it learned to use the walls. Only dodging gets some extra help, because a hit comes too late to show which of the last twenty moves was the wrong one.

### Its own opponent

The driver practises against itself. All tanks in training are driven by the same network, so the opposition gets better exactly as fast as it does. This is called **self-play**.

It has a catch: a network that only plays its newest self can forget how to beat simple tricks. So in a quarter of the games, half of the tanks are driven by an older copy. And half of the time the network is shown its own moves in a mirror. What works to the left works to the right as well, so every round teaches it twice as much.

There are no language models in training. They would be far too slow. The orders are drawn at random, and the driver learns to follow whatever it is told.

### 292 million moves

One move is a tenth of a second at the keys. The driver has made 292 million of them, which is 338 days of driving without a break. The laptop got through that in about ten hours, because it plays 256 games at once and doesn't have to draw any of them.

<img src="docs/img/learning.svg" width="560" alt="How good the driver was after how much practice, in Elo points as in chess, where random keys are worth 0. A driver from scratch climbs to 780 in ten million moves. The driver of the game had 203 million moves behind it when the rules changed. Under the new rules it began at 700 and ended at 920, after 292 million.">

The picture measures strength in **Elo points**, the rating system of chess. Whoever has 400 points more wins ten times as often as the other.

On the left is a driver that starts from nothing. The first half million moves bring the most, and they take less than two minutes: it shoots itself only half as often and starts to get out of the way. After that, every step up takes about twice as long as the one before.

On the right is the driver of the game. For its first 203 million moves, the rules were different: always a maze, and only one shell at a time. When the new rules came, even a beginner with ten million moves was better. After 89 million more, it was the other way round. Now it gets away from 93% of the shells that are fired straight at it from up to two and a half cells away. A tank that stands still gets away from 13%. And against its own former self it wins 8 of 10 rounds.

You can watch this happen. The time machine in the game puts drivers with less practice into all four tanks, from ten million moves down to none at all. The orders stay as good as ever. The driving does not.

![A maze, two tanks left. QWEN and LLAMA have shot themselves. QWEN says: I know the problem is there but I don't know how to fix it.](docs/img/untrained.png)

*The same four teams with drivers that have never practised. QWEN has just shot itself, for the 13th time.*

<details>
<summary>For specialists: the training settings, and how the driver survived three changes of the rules</summary>

| | |
|---|---|
| Method | PPO (proximal policy optimization) with self-play |
| Networks | two of the same size, 2 × 512 neurons with tanh. One presses the keys, the other one estimates how well things are going and is only needed in training |
| Per update | 256 games × 4 tanks × 64 moves, 2 passes in batches of 8,192 |
| Discount, GAE λ, clipping | 0.995, 0.95, 0.2 |
| Learning rate | Adam, 3e-4, falling to 15% of that |
| Entropy bonus | 0.014, falling to 0.002 |
| Opponents | in 64 of the 256 games, two of the four tanks are driven by one of up to 30 older copies |
| Speed | about 5,000 moves a second on four processor cores |

The rules changed three times during training, and the driver never had to start over. When there were more tanks to watch, it got more senses and more neurons, connected with weights of zero. Zero means "I don't care", so on its first day the bigger network drove exactly like the small one, and then learned to use its new parts. When there were fewer tanks again, the senses for the missing ones were cut out. The new arenas and weapons came with the first trick once more: twice as many neurons in each row, and new senses for what is coming.

</details>

## Results

### Which team wins?

A single round depends a lot on luck. To see which team plays best, you need thousands, and at normal speed 57,330 rounds would take more than two weeks. So there is a league without language models. The tanks follow the tactics of the four coaches, and each of them makes the mistakes that its commander made in the test, just as often. That takes 27 minutes.

| Team | Rounds won | Tanks destroyed per round |
|---|---|---|
| QWEN | 24.7% | 0.60 |
| DEEPSEEK | 23.9% | 0.61 |
| LLAMA | 21.2% | 0.68 |
| GEMMA | 20.5% | 0.68 |

The shares are good to within 0.4 points. One round in ten has no winner.

**Patience beats aggression.** The two best teams seldom drive up to anybody. QWEN shoots from afar 71% of the time, and DEEPSEEK spends nearly half of its time hiding. LLAMA and GEMMA drive up to somebody about half of the time. They destroy more tanks that way, but the last one standing wins, not the one with the most hits.

**Obedience isn't everything.** LLAMA's commander does almost exactly what its coach wants, and the team still only comes third. DEEPSEEK's commander makes the most mistakes, and the team comes second.

### What these results don't say

This is not a benchmark for language models. It shows which of these four teams plays this one game best, with these tactics. The differences are small, and with new tactics the order can change. It says nothing about how good the models are at anything else.

## The software

<img src="docs/img/system.svg" width="560" alt="Before the match, train.py teaches the driver by self-play and writes driver.npz, and coach.py has four big language models write tactics, tests them in practice rounds and writes tactics.json. During the match, server.py runs the game 30 times a second with the rules in sim.py. It sends 30 frames a second to the page and gets the keys of a person back. It sends short reports to Ollama, which runs the four small language models, and gets the odds of each rule back.">

**One set of rules.** All the rules are in one file, `sim.py`. The training runs 256 games of it side by side, the match runs one of it in real time. So the game you watch is exactly the one the driver learned.

**A server and a page.** `server.py` moves the match forward 30 times a second and sends every frame to the page in the browser. The page is one HTML file without any libraries. It draws everything itself and makes every sound on the spot. When no page is open, the match stands still.

**A version without a server.** The [recorded match](https://roeliig.github.io/turing-tanks/) is the same page. When it finds no server, it plays a file with recorded frames instead.

All of this runs, and was trained, on one laptop with four processor cores, 16 GB of memory and no graphics card worth mentioning. This is what makes it possible:

- **Small models, packed tightly.** Most weights of the commanders are stored in 4 bits instead of 16. That costs a little precision and saves two thirds of the space. All four together take 3.3 GB on the disk and a good 4 GB of memory.
- **The big models stay at home.** The coaches do their work before the match. All that is left of them during the match is a page of rules.
- **The long page is read only once.** The rules and examples are the same for every question. [Ollama](https://ollama.com), the program that runs the models, remembers how far it had read, so an order only costs the few new lines.
- **One at a time.** The commanders take turns. [All four at once would be slower](LESSONS.md#everybody-talked-at-once) for each of them.
- **The game comes first.** On Windows, the language models run with less priority than the game and the picture. If the processor is busy, an order comes a little later, but nothing stutters.
- **Fast rules.** At its first start, the game turns its rules from slow Python into fast machine code, with [Numba](https://numba.pydata.org). That is what the first half minute is for.

The internet is only needed once, to download the models.

## What the screen shows

- **The cards** left and right of the arena, one per tank: the order, the tactics of the coach with the odds that the commander gives each rule, wins, kills, how often it obeyed, and how its team did in [the league](#which-team-wins). Click a card to follow that tank. The score starts at zero with the first round that all four models play from the beginning.
- **X-ray** (`X`) shows what the tank you follow sees. The dotted road leads to where the order sends it, and the line is where a shot would go right now. Small arrows show every direction in which a shot would reach somebody. When something is coming, you also see the nine ways out the driver is weighing. A way that ends in a square is safe. One that ends in a cross is not.
- **The dark strip** below the arena: on the left the very text the commander is reading, on the right the network at work.
- **The bar above a tank** shows how far its strong weapon has loaded.
- **The replay** after every round shows the last kill in slow motion. Meanwhile the commanders already study the next arena.
- **Drive** (`Enter`) lets you take the wheel of a tank. Its language model stays in command and gives its orders to you, in big letters on the floor. Next to your keys you see what the network would have pressed. The same rules count for you: while the order is to hide, you can't open fire.
- **The time machine** puts drivers with less practice into all four tanks.

Drive and the time machine need the real game. The recorded match doesn't have them.

## Questions

**Is it a chatbot playing a video game?**
Half of it. The language models decide what to go for. The driving, dodging and shooting is done by a second, much smaller network that was trained for exactly this game.

**Does anything learn while I watch?**
No. The practice and the training are over. The commanders remember nothing from one order to the next.

**How can I tell that the driver learned, and wasn't just programmed?**
Try the time machine. It is the same program at every stage, only the 370,186 numbers are different.

**Does the driver cheat?**
It gets help. The game works out for it where shells are going to fly. In return it has the reaction time of a person, and its shells obey the same rules as everybody's.

**Does anything leave my computer?**
No. The models are downloaded once. From then on everything runs on your computer, and the server only talks to the page and to Ollama on the same machine.

**Can I use other language models?**
Yes. Change one line and let the new model practise. The [recipe](CONTRIBUTING.md#recipes) is in CONTRIBUTING.md.

**Can I play myself?**
Yes, press `Enter` in the real game. You drive, and the language model gives you orders.

## Glossary

| Word | What it means here |
|---|---|
| **Language model** | A program that has learned to guess how a text goes on. The coaches and the commanders. |
| **Token** | A small piece of text, often a word or a part of one. Language models read and write in tokens. |
| **Neural network** | A calculation with a great many adjustable numbers that are found by training. The driver is one, and so is every language model. |
| **Neuron** | One small step of that calculation: multiply, add up, squash. |
| **Weight** | One of the adjustable numbers. It says how much an input counts. |
| **0.6B, 1B, 8B** | In the name of a language model: roughly how many billion weights it has. |
| **Training** | Adjusting the weights, bit by bit, until the results are good. |
| **Reinforcement learning** | Training by trial and error, with points instead of explanations. |
| **Self-play** | Practising against yourself. |
| **PPO** | Short for "proximal policy optimization", the method behind step 4 of the training. It keeps every nudge small, so that one lucky game can't ruin what the network already knows. |
| **Elo points** | A measure of strength that comes from chess. 400 points more mean winning ten times as often as the other. |
| **Bank shot** | A shot that reaches its target off a wall. |
| **Own goal** | Being destroyed by your own shot. |
| **Cell** | One square of the arena, which is 10 by 6 of them. All distances and speeds are measured in cells. |

## Where to find it in the code

| If you want to see ... | look at |
|---|---|
| the rules: driving, walls, shells, weapons | `tick()` in [sim.py](sim.py) |
| the 199 senses | `observe()` in [sim.py](sim.py) |
| the points | `advance()` and `progress()` in [sim.py](sim.py) |
| the training loop | `main()` in [train.py](train.py) |
| what the coaches are told | `BRIEF`, `scout()` and `ask()` in [coach.py](coach.py), or run `python coach.py show` |
| everything the coaches wrote, with its results | [coaches.json](coaches.json) |
| how a commander finds its examples and loses its favourite number | `learn()` and `weigh()` in [coach.py](coach.py) |
| how a rule is found and carried out | `facts()` and `command()` in [sim.py](sim.py) |
| what the commanders are told | `brief()` and `look()` in [commander.py](commander.py) |
| how an order is read from the odds | `ask()` in [commander.py](commander.py) |
| the trash talk | `LINES` and `react()` in [commander.py](commander.py) |
| a match from start to end | `play_round()` in [server.py](server.py) |
| the driver at work, in a few lines | `Driver` in [server.py](server.py) |
| the self-check of the rules | [check.py](check.py) |
