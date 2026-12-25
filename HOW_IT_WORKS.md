# How Turing Tanks works

You don't need to know anything about AI to read this. The first section takes a minute and is enough to tell a friend what this is. The rest is for when they ask "but how?".

1. [The one-minute version](#the-one-minute-version)
2. [The game](#the-game)
3. [Why every tank has a team](#why-every-tank-has-a-team)
4. [The coach: tactics from a language model](#the-coach-tactics-from-a-language-model)
5. [The commander: getting an order out of a text](#the-commander-getting-an-order-out-of-a-text)
6. [The driver: what a neural network is](#the-driver-what-a-neural-network-is)
7. [How the driver learned](#how-the-driver-learned)
8. [What went wrong, and what it taught](#what-went-wrong-and-what-it-taught)
9. [How it fits on a laptop](#how-it-fits-on-a-laptop)
10. [What you see on the screen](#what-you-see-on-the-screen)
11. [If somebody asks](#if-somebody-asks)
12. [Glossary](#glossary)
13. [Where to look in the code](#where-to-look-in-the-code)

## The one-minute version

Four tanks hunt each other through a maze. Each one belongs to a family of language models, the kind of program behind today's chatbots: QWEN, GEMMA, LLAMA and DEEPSEEK. And each one has a team of three.

The **coach** is a big version of the model. It works before the match only. It writes the tactics, a handful of rules like "If my gun is empty and the closest enemy is near: hide." The tank then plays hundreds of practice rounds by them. The coach reads how it went and writes new ones. In the end the best ones count.

The **commander** is a small version of the same model, small enough that all four run on one laptop during the match. It reads a short report about the battle and says which of its coach's rules counts now. An answer takes it less than half a second, but the four share the laptop with the game, so each has its turn only every two seconds.

In two seconds a shell crosses four and a half cells of the maze. No commander could ever steer out of the way in time. That is the job of the **driver**: a small neural network that looks at the battle ten times a second and presses the keys. Nobody programmed it to aim, to dodge or to shoot off a wall. It began by pressing random keys, got points when things went well, lost points when they didn't, and practised for over 200 million moves. The rest it worked out on its own.

The game is the same for all four tanks, and so is the driver. Whatever one of them does differently comes from its language model.

## The game

The rules come from [AZ](https://www.y8.com/games/az), a browser game in which three tanks chase each other through a maze. They were measured from recordings of the original instead of guessed:

- **Driving.** Two cells a second forwards, a little over one in reverse. The gun is fixed to the hull, so to aim you have to turn the whole tank.
- **Walls.** Touch one and you stop dead. There is no sliding along it: back off or turn away first.
- **One shell at a time.** A shell flies only a little faster than a tank drives, bounces off walls like light off a mirror and vanishes after ten seconds. Until it is gone, your gun is empty.
- **A shell has no friends.** If yours comes back off a wall, it gets you too.
- **Winning.** The last tank standing wins, but the round runs on for three more seconds. If the winner is caught by a shell that is still in the air, nobody wins.

Every four seconds or so a crate with a special weapon appears:

| Crate | What it does |
|---|---|
| Laser | A beam that hits at once, bounces included. A dotted line shows where it will go. |
| Gatling gun | Spins up for 0.4 seconds, then fires 15 small, fast bullets in one second. |
| Missile | Flies straight for two seconds, then hunts whoever is nearest by road. That can be the tank that fired it. |
| Bomb | Flies like a shell until you press fire again. Then it bursts into 24 splinters. |

Two things are different from AZ on purpose: four tanks instead of three, and a maze that always has 10 by 6 cells. It is a new one every round.

## Why every tank has a team

Imagine a shell coming at you from two cells away. It arrives in less than a second.

A language model, though, has its turn only every two seconds. By the time it says "left!", there is nothing left to steer.

The first version of this game had no driver. The tanks moved in turns, like pieces on a board, because everybody had to wait for the slowest model. It worked, and it felt nothing like AZ. (It is still in the history of this repository, under the tag `turn-based-version`.)

So the language models got a different job, and there are two of them for every tank, because thinking well and answering fast don't go together on a laptop. The big one takes about a minute for an answer. It is good enough to come up with a plan, and far too slow for a match. The small one answers in less than half a second. It is fast enough for a match, but [it has no plan of its own](#six-models-and-no-idea).

It works like a football team. The coach writes the plays before the game. On the field somebody looks at what is going on and calls the play that fits. And the legs do the running without being told how to run.

<img src="docs/img/team.svg" width="560" alt="Coach, commander and driver of one tank. The coach, a big language model, writes the rules before the match and tries them out in hundreds of practice rounds. The commander, a small language model, reads a few lines of text and says which rule counts now. The driver, a small neural network, gets 188 numbers from the maze and decides about the keys ten times a second. In two seconds a shell crosses four and a half cells.">

If a shell comes, the driver dodges first, whatever the order says. If another enemy rolls in front of the gun on the way, it fires. Only one thing it may not do on its own: open fire while its order is to hide or to get a weapon. That way the tactics really count.

And if the first order hasn't come yet, or an order has become pointless because the target is already gone? Then the driver goes for the nearest enemy until the next one arrives.

## The coach: tactics from a language model

### What it gets to read

A page about the game and its job. It knows nothing else: no recording, no picture, no tip. This is part of it:

```
You are the coach of a robot tank. It fights against three other tanks in a small maze. All four
fight each other, and the last tank standing wins the round. If two or more are left after
75 seconds, nobody wins.

- A tank has only one shell. After a shot its gun is empty until that shell has hit a tank or is
  gone, which can take ten seconds. A tank with an empty gun cannot shoot.
- Your tank has a trained driver. It aims, shoots and dodges on its own, but it only shoots while
  the order is to attack.

You write the tactics: two to six rules. Every two to three seconds your tank gets a new order. The
rules are read from top to bottom, and only the first one that fits counts.
```

There are eleven conditions to choose from, such as "my gun is empty", "the closest enemy is near" or "only one enemy is left", and four orders: attack the closest enemy, attack an enemy that cannot shoot, get the closest weapon, or hide. A rule is one or two conditions and an order. That sounds like very little, but there are [many millions of ways](#how-many-tactics-are-there) to fill a page with them.

The coach cannot write anything that is not a rule. A language model writes [one small piece of text after another](#a-machine-that-guesses-how-a-text-goes-on), and at every step the program only lets it choose among the pieces that still lead to a proper rule.

### Practice

Then the tactics are put to the test: about 900 rounds of the real game, without a picture. The opponents are a few sparring partners and the best tactics that the other coaches have come up with so far. Before a coach writes the next ones, it reads two things. The first is a scouting report about 30 experiments, and the second is how its best tactics did, rule by rule. This is from the next one for DEEPSEEK:

```
WHAT PRACTICE HAS SHOWN. In each of these experiments a tank had one single rule and attacked the
closest enemy otherwise. Without any rule it won 23% of the rounds. With one rule, by situation:
...
- only one enemy is left: attack an enemy that cannot shoot 22%, get the closest weapon 22%, hide 12%
- all three enemies are left: attack an enemy that cannot shoot 21%, get the closest weapon 21%, hide 26%

YOUR BEST TACTICS SO FAR, won 25.9% of the rounds
...
3. If the closest enemy is far: hide. (in force 55% of the time: destroys 0.1 tanks a minute, is
   destroyed 0.7 times a minute)
4. Otherwise: attack the closest enemy. (in force 17% of the time: destroys 5.4 tanks a minute, is
   destroyed 6.3 times a minute)
```

It writes down what it thinks about that, and then its next tactics. After four sessions, the best ones it ever had went into the match. Rules that change nothing are struck out first, because coaches like to write three in a row that all say "attack the closest enemy".

### What they came up with

| QWEN | GEMMA |
|---|---|
| 1. If my gun is empty and the closest enemy can shoot: hide.<br>2. If my gun is empty and a weapon is nearby: get the closest weapon.<br>3. Otherwise: attack the closest enemy. | 1. If my gun is empty and a weapon is nearby: get the closest weapon.<br>2. If my gun is empty: hide.<br>3. Otherwise: attack the closest enemy. |

| LLAMA | DEEPSEEK |
|---|---|
| 1. If a weapon is nearby and the closest enemy is far: get the closest weapon.<br>2. If my gun is empty and the closest enemy can shoot: hide.<br>3. Otherwise: attack the closest enemy. | 1. If my gun is empty and the closest enemy can shoot: hide.<br>2. If only one enemy is left: attack the closest enemy.<br>3. If the closest enemy is far: hide.<br>4. Otherwise: attack the closest enemy. |

All four had the same thought: don't fight with an empty gun. Three of them also fetch a weapon when one is nearby. DEEPSEEK, the biggest of the four, had another idea: keep your distance, let the others shoot each other, and only hunt the last one.

### Are they any good?

Anybody can write rules. So there is a fifth coach, and it rolls dice. It gets as many tries as the others, its tactics go through the same practice, and its best ones count too. A coach that can't beat the dice hasn't understood anything.

The dice won. Was that luck? To find out, nine more dice got 14 rolls each, which is how many tries DEEPSEEK had. Then the best of everybody met in new games, about 5,000 rounds for each:

| Who wrote the tactics | Rounds won |
|---|---|
| Nobody: always hide | 10.0% |
| Nobody: always attack the closest enemy | 20.2% |
| Nine more dice, the best of 14 rolls each | 22.4% on average, from 18.4 to 25.6% |
| LLAMA | 22.2% |
| QWEN | 22.5% |
| GEMMA | 23.4% |
| DEEPSEEK | 24.4% |
| The dice that took part from the beginning | 26.0% |

Give or take one point each. So all four coaches found something that is better than having no tactics at all. But three of them did no better than dice usually do, and even DEEPSEEK was beaten by three of the ten.

How can dice be so good at this? Because the practice does the real work. If you try 14 things and keep the best one, you get far without understanding anything. That is no trick, by the way. It is how [the driver learned](#how-the-driver-learned) to drive.

### How many tactics are there?

One or two out of ten conditions and one of four orders make 220 different rules, and one that always counts makes four more. That gives 224 × 224 = 50,176 ways to write two rules in a row, and more than 126 million million ways to write six. Trying them all out is not an option. You need an idea, or luck.

## The commander: getting an order out of a text

### A machine that guesses how a text goes on

A language model has read an enormous amount of text and learned one thing from it: guessing what comes next. Give it "Once upon a", and it is nearly sure that "time" follows. It writes by guessing one small piece of text after another. Such a piece is called a **token**, and it is often a word or a part of one.

That is all it does. Everything a chatbot can do grows out of it. And it means there is a neat way to get an order out of a language model: hand it a text in which the next word can only be an order.

### The text

Every question begins with the same page: what the job is, the rules of its coach, and 24 worked examples. It starts like this:

```
You command a tank in a maze battle against three other tanks. Your driver steers, dodges and shoots.
You choose what the driver goes for.
These are the rules of your coach. The first one that fits counts.
1. If a weapon is nearby and the closest enemy is far: get the closest weapon.
2. If my gun is empty and the closest enemy can shoot: hide.
3. Otherwise: attack the closest enemy.

Gun: empty
Closest enemy: GEMMA, far, can shoot
Weapon nearby: gatling
Rule #1: get the closest weapon
```

After the examples comes the report about the battle as it is right now. It only has the lines that these rules ask about. This one is from a real match of LLAMA:

```
Gun: empty
Closest enemy: DEEPSEEK, far, can shoot
Weapon nearby: none
Rule #
```

And there the text stops, in the middle of a line. The model can't help it: it carries on, with a number.

### The odds

A language model never has just one next word in mind. It has odds for every word it knows, and the program looks at those. For the report above, LLAMA gave:

| Rule | Its odds |
|---|---|
| 1. Get the closest weapon | 26% |
| 2. Hide | 32% |
| 3. Attack the closest enemy | 42% |

The likeliest rule becomes the order, however close it was. Here that was a mistake: the gun is empty and DEEPSEEK can shoot, so its coach would have said "hide". LLAMA drove at it all the same. The bars on the cards in the game are exactly these numbers, new for every order.

Reading the odds is quicker than waiting for a written answer, because a single token is enough. And the model never gets the chance to ramble.

### Does it obey?

Not always. It is a very small model, and reading three or four lines and drawing the right conclusion is work for it. After its practice, every commander was asked about all the situations that had come up in 1,200 practice rounds. GEMMA's tank does what its coach wants in 97% of them, QWEN's in 92%, LLAMA's in 78% and DEEPSEEK's in 76%. So the coach with the best tactics has the commander that listens the least.

You can watch that. When a commander wants something else than its coach, its card says so, and at the bottom stands how often it has obeyed so far. That is part of the contest too: good tactics are worth little when nobody follows them.

To try out another model, change one line in `commander.py` and let it practise with `python coach.py drill`.

### Who wins?

A single round depends a lot on luck. To see which team plays best you need thousands, and at normal speed 72,266 of them take two and a half weeks. So there is a league without language models. The tanks play by the tactics of the four coaches, and each of them makes the mistakes that its commander made in the test, just as often. That takes ten minutes.

| Team | Rounds won | Others destroyed in a round |
|---|---|---|
| DEEPSEEK | 24.8% | 0.49 |
| GEMMA | 23.5% | 0.89 |
| QWEN | 21.4% | 0.81 |
| LLAMA | 20.8% | 0.77 |

Give or take 0.3 points. One round in ten ends without a winner.

DEEPSEEK shoots the least and wins the most, although it listens the least. It keeps away while the others shoot each other. GEMMA has the most obedient commander and destroys the most tanks.

### Trash talk

When a tank is hit, and when it wins, its commander gets another text to carry on. A sentence to set the scene, a few examples of what tanks say, and then the news: `GEMMA lost. QWEN shot GEMMA off a wall. GEMMA says: "`

Whatever comes next is what you read on the card. Nobody writes these lines. The program only drops what breaks off in the middle or was said a moment ago, and lets the model try again. A few that really came up in test matches:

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

Ten times a second, the driver gets 188 numbers. They are its senses, and all it knows of the world. Three of them, as an example:

- `0.5` The next wall straight ahead is one and a half cells away.
- `1` My gun is loaded.
- `0.375` If I keep driving forwards, a shell will hit me in 0.3 seconds.

<details>
<summary>All 188 senses</summary>

| What the driver is told | Numbers |
|---|---|
| How far the walls are, in 16 directions | 16 |
| Would I touch a wall if I drove on, backed up, turned left, turned right? | 4 |
| My gun: may I fire, with what, and how long until my shell is gone? | 8 |
| My bomb: is one out there, is an enemy near it, am I near it? | 3 |
| My order: attack, get something, or hide | 3 |
| The road to where the order sends me | 3 |
| Each of the three enemies: where it is, where it points, how it moves, how far it is by road, whether I can see it, whether it is loaded and with what, whether it is aiming at me | 3 × 16 |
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

The numbers in the picture are made up to be easy. In the real driver, a neuron has 188 lines coming in, and nobody chose what it should stand for.

### All of them

<img src="docs/img/network.svg" width="560" alt="The whole driver. At the top the 188 senses, below them two rows of 256 neurons, at the bottom ten answers in three groups: forward or back, left or right, fire or not. The lines are the strongest signals behind the keys it is pressing.">

Every small square is one number: bright when it is above zero, sand-coloured when it is below. The lines are the strongest signals behind the keys. The game shows this live, in the dark strip below the arena.

256 of these neurons look at the 188 senses. Another 256 look at the results of the first row. Ten outputs look at the second row. Everything is connected to everything in the row before, which makes 188 × 256 + 256 × 256 + 256 × 10 lines, and every line has a weight of its own. Add one more number per neuron, a kind of head start, and you get **116,746 numbers**.

That is the whole driver. It takes up half a megabyte, less than a photo on your phone.

The ten outputs form three groups, and in each group the highest one gets its way:

- forward, back, or neither
- left, right, a tap to the left, a tap to the right, or straight on
- fire, or don't

A tap turns the tank by 8 degrees instead of 25. That is what aiming takes.

A language model is a neural network too, by the way, only a far bigger one of a different build. The smallest commander, QWEN, has about 750 million weights. That is more than six thousand times as many as a driver has.

## How the driver learned

A new driver starts with random weights, and that is how it drives. In the first 100,000 moves, four out of five tanks that die have shot themselves, and a round is over after five seconds.

What comes next is called **reinforcement learning**. It works the way you teach a dog: no explanations, only treats. The same thing happens over and over:

1. The network plays. 256 games at the same time, with four tanks in each.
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

Whom does it practise against? Itself. All tanks are driven by the same network, so the opposition gets better exactly as fast as it does.

That has a catch: a network that only plays its newest self can forget how to beat simple tricks. So in a quarter of the games, half of the tanks are driven by an older copy. And half of the time the network is shown its own moves in a mirror. What works to the left works to the right as well, so every round teaches it twice as much.

There are no language models in training. They would be far too slow. The orders are drawn at random, and the driver learns to follow whatever it is told.

### How much practice

One move is a tenth of a second at the keys. 203 million moves are 234 days of driving without a break. The laptop got through that in about five hours, because it plays 256 games at once and doesn't have to draw any of them.

The game changed twice on the way, and the driver never had to start all over. After 121 million moves it grew from four tanks to six, so the driver got a bigger brain: more senses and more neurons, connected with weights of zero. Zero means "I don't care", so on its first day the bigger network drove exactly like the small one. Then it learned to use its new parts. When the game went back to four tanks, the senses for the two farthest enemies were simply cut out. It didn't mind: a tank that isn't there looks just like one that has already been hit.

### One driver for all

All four tanks have the very same driver. That is on purpose. If each had its own, nobody could tell whether a tank wins because of its language model or because of the network at the keys. This way, whatever differs comes from the coach and the commander.

### Go back in time

<img src="docs/img/learning.svg" width="560" alt="How good the driver was after how much practice: from 0 points with random keys to 600 after 10 million moves and 850 after 203 million">

The points are counted as in chess: with 100 more you win 64% of the rounds that somebody wins, with 400 more 91%. The start is steep. After 10 million moves, less than half an hour of training, a driver has 600 points. For the next 250, the real one needed another 190 million moves.

The dip in the middle is the time when the tanks [rammed each other](#the-tanks-rammed-each-other). The leap after it came with the new points.

You can watch this happen: the time machine in the game puts drivers with less practice into all four tanks, from none at all to ten million moves. The orders stay as good as ever. The driving does not.

These stages belong to a second driver, which started from zero when the game had six tanks.

## What went wrong, and what it taught

Most of the work was seeing something odd and finding out why. Nine examples.

### Six models, and no idea

For a while there were six tanks, with six language models and one driver for all. Every model got the same three rules. It looked great. Then somebody watched it and asked: if they all have the same driver and the same rules, how can I tell which model plays better?

You couldn't. So the rules had to go, and every model should decide for itself. It was tested before anything was built, and it failed. In 50 situations, nearly all six wanted to attack the closest enemy whatever the report said. And with other examples in front of it, LLAMA gave the same order as before in only 18% of them. That is no opinion. That is an echo of the examples.

The next idea: a bigger version of each model decides what its driver gets points for, and so shapes its character. A trial with six made-up characters, from a daredevil to a coward, ran for 20 minutes. All of them still drove much the same.

The third idea held. With one and the same driver, the best of 128 rolled tactics won 25 of 100 rounds and the worst 9. So tactics do matter, and big language models can write them. That is where the coaches come from. Two of the six models had to leave, because four teams that play well are better than six that don't.

*Lesson: test the idea before you build it. Two out of three were wrong.*

### The coaches and the dice

At first a coach only read how many rounds its tactics had won. It threw them away and wrote new ones, every time. LLAMA went from 23 to 25 to 27% in three sessions, and that looked a lot like learning.

It wasn't. After a few hundred rounds, luck alone is good for three points up or down. In the next attempt it was the dice that came to 25%. So the coaches got more to work with. First the numbers for every single rule: nothing changed. Then they were asked to change only one thing at a time, and one of them proposed the same three changes over and over. Then they got the scouting report. It says in plain numbers that hiding pays while all three enemies are left. Only GEMMA took that up, and only for an empty gun. It is the very rule with which the dice won.

*Lesson: always let dice play along. Without them we would have been proud of our coaches.*

### The four cowards

The three best of the 128 rolled tactics had one thing in common: "If all three enemies are left: hide." Let the others shoot each other, then finish the last one. One such tank among three normal ones wins 27% of the rounds, the others 21% each.

And when all four think of it? Then nobody comes out. 39% of the rounds end without a winner, and a round takes a minute instead of 20 seconds. Clever for one, dull for everybody.

So now a round that nobody wins counts as lost for all of them, and the coaches practise against each other's best tactics. If the others are hiding, you had better go and get them.

*Lesson: a good plan depends on what the others plan.*

### The tanks rammed each other

Early drivers were rewarded for kills and for getting closer to the enemy. They took that seriously. They drove up until the barrel all but touched the other tank, and then they fired. Two out of three deadly shells had been in the air for less than a tenth of a second.

Three changes fixed it. A kill from far away is worth more. Nobody gets points for coming closer than two cells. And a driver notices somebody else's shot only after a third of a second, about as long as a person needs, because against perfect reflexes a shot from far away never hits. After eight minutes of practice with the new points, the typical distance at the kill had gone from 0.67 cells to 1.23.

*Lesson: a network does what you reward, not what you meant.*

### The lucky seat

As a test, all four tanks of that time got the same driver and the same orders. Everyone should have won a quarter of the rounds. After 2,990 rounds, DEEPSEEK had won 28% of them and QWEN 23%.

The reason was a tie. When two enemies were equally far away, every tank picked the one that came first in the list, and the list began with QWEN and ended with DEEPSEEK. Everybody was hunting QWEN a little more than the others. Now the straight-line distance settles a tie. In the next 6,855 rounds, everyone won 25%, give or take half a point.

*Lesson: before you compare players, let identical ones compete. It has to be a draw.*

### Small models don't listen, they imitate

At first the models got a list of all enemies and weapons with their distances, and clear instructions on how to choose. In a test with about 40 real situations each, the four models gave the right order in only 16 to 29% of the cases. QWEN said "hide" every single time. The other three wanted a weapon in two cases out of three, though it was hardly ever right. Finding the smallest number in a list was too much for them.

So the program now does the comparing and hands over finished roles, "Closest enemy" and "Weapon nearby". The chat became a text to carry on. The examples became the real teachers, and they matter more than one would like: sets of examples that look equally good to a person made the difference between 79% and 91%. That is why every commander now tries out ten sets and keeps the one with which it makes the fewest mistakes.

*Lesson: with small models, show, don't tell. And measure, because you can't see which examples are good.*

### DEEPSEEK repeated itself

DEEPSEEK had found a favourite line. In one test it said "Real tanks do not need a laser" six times out of sixteen, even after it had been hit by a bomb.

The line was ours. For each occasion there were just two examples spoken by a tank called DEEPSEEK, and the model stuck to what it had supposedly said before. With more of them it even began to invent: "Real tanks do not need missiles, LLAMA." It still likes to quote itself, but no longer the same line every time.

*Lesson: a language model takes the text it is given for the truth, also about itself.*

### Everybody talked at once

In the days of the six tanks, all commanders thought at the same time at first. In their first real match an order took 1 to 2.4 seconds, depending on the model, and the first one of a round 3 to 8. One of them spoke up when half the round was over.

Four processor cores don't get more done because six models pull at them. Everyone just gets slower. So now they take turns: one thinks, the others wait. And while you watch the replay, the commanders already study the next maze, so most of the first orders are ready before the round begins.

With four of them, an order now takes between 0.1 and 0.4 seconds, even with the game on the screen.

*Lesson: a queue can be faster than a crowd.*

### The duel that never ended

Sometimes the last two tanks stood on both sides of a corner and waited. Each had learned that whoever comes round first gets shot. So nobody came, until time was up.

Two small things ended that. Standing still now costs a little in training. And in the game, the driver doesn't always take its first choice but, very rarely, its second. In one round out of a hundred the tanks waited until the end before that. Now it is one in five hundred.

*Lesson: two perfect players can be very boring. A pinch of chance helps.*

## How it fits on a laptop

All of this runs, and was trained, on one laptop with four processor cores, 16 GB of memory and no graphics card worth mentioning. What makes that possible:

- **Small models, packed tightly.** The commanders have between 0.75 and 1.8 billion weights each. Most of these are stored in 4 bits instead of 16, which costs a little precision and saves two thirds of the space. All four together take 3.3 GB on the disk and a good 4 GB of memory.
- **The big ones stay at home.** The coaches have 3 to 8 billion weights and need about a minute for one answer. They did their work before the match. What is left of them is a page of rules.
- **The long page is read only once.** The rules and examples are the same for every question. [Ollama](https://ollama.com), the program that runs the models, remembers how far it had read, so an order only costs the few new lines.
- **The game comes first.** Windows gives the models less priority than the game and the picture. If the processor is busy, an order comes a little later, but nothing stutters.
- **Compiled rules.** At its first start the game turns its rules from slow Python into fast machine code. That is what the half minute of waiting is for.

The internet is needed once, to download the models. After that you can pull the plug.

## What you see on the screen

- **The cards** left and right of the arena, one per tank: the order, the tactics of the coach with the odds the commander gives each rule, wins, kills, how often it has obeyed, and how its team did in [the league](#who-wins). Click a card to follow that tank.
- **X-ray** (`X`): the dotted road to where the order sends the tank, the line a shot would take right now, small arrows for every direction in which one would reach somebody, and, when a shell is coming, the nine ways out it is weighing. A way that ends in a square is safe. A way that ends in a cross is not.
- **The dark strip**: on the left the very text the commander is reading, on the right the network at work.
- **The replay**: after a round, the last kill once more in slow motion, while the commanders study the next maze.
- **The start**: four tanks standing still for 1.5 seconds, or for up to 4 if an order is still missing.
- **Drive** (`Enter`): take the wheel of the tank you are following, with `W` `A` `S` `D` or the arrow keys and the space bar. Its language model now gives its orders to you, in big letters on the floor, and beside your keys you see what the network would have pressed. `Enter` or `Esc` hands the wheel back.
- **The time machine**: drivers with less practice, [as above](#go-back-in-time).
- **Sound** (`M`), **full screen** (`F`) and **pause** (`P`).

## If somebody asks

**"So it's a chatbot playing a video game?"**
Half of it. The language model decides what to go for. The driving, dodging and shooting is done by a second, much smaller network that was trained for exactly this game.

**"What was trained here?"**
The driver, from random numbers, on the laptop. The language models were not trained. They are used as published. The coaches only read how their last tactics did, and the commanders only got examples.

**"Which model is the best?"**
At chess, at poems or at your homework? This game can't tell you. At this one it is DEEPSEEK, but not by much: its team won 24.8% of the rounds in [the league](#who-wins), the last one 20.8%. A single round depends a lot on luck, so watch more than one.

**"Does it learn while I watch?"**
No. The training is finished. The network stays as it is while you watch, and the commanders remember nothing from one order to the next.

**"How do you know that it learned, and wasn't just programmed?"**
Use the time machine. It is the same program at every stage. Only the 116,746 numbers are different.

**"Is the driver cheating?"**
It gets help. The game calculates for it where shells are going to fly. In return it is given the reaction time of a person, and its shells obey the same rules as everybody's.

## Glossary

| Word | What it means here |
|---|---|
| **Language model** | A program that has learned to guess how a text goes on. The coaches and the commanders. |
| **Token** | A small piece of text, often a word or part of one. Language models read and write in tokens. |
| **Neural network** | A calculation with a great many adjustable numbers, found by training instead of being written by a person. The driver is one, and so is every language model. |
| **Neuron** | One small step of that calculation: multiply, add up, squash. |
| **Weight** | One of the adjustable numbers. It says how much an input counts. |
| **Training** | Turning the weights, bit by bit, until the results are good. |
| **Reinforcement learning** | Training by trial and error, with points instead of explanations. |
| **PPO** | The recipe for step 4, the nudging: keep every nudge small, so that one lucky game can't ruin what the network already knows. Short for "proximal policy optimization". |
| **Self-play** | Practising against yourself. |
| **0.6B, 1B, 8B** | Roughly how many billion weights a language model has. |
| **Bank shot** | A shot that reaches its target off a wall. |
| **Own goal** | Being killed by your own shot. |
| **Cell** | One square of the maze. All distances and speeds are measured in cells. |

## Where to look in the code

| If you want to see ... | look at |
|---|---|
| the rules: driving, walls, shells, weapons | `tick()` in [sim.py](sim.py) |
| the 188 senses | `observe()` in [sim.py](sim.py) |
| the points | `advance()` and `progress()` in [sim.py](sim.py) |
| the training loop | `main()` in [train.py](train.py) |
| what the coaches are told | `BRIEF`, `scout()` and `ask()` in [coach.py](coach.py) |
| how a commander finds its examples | `drill()` in [coach.py](coach.py) |
| how a rule is found and carried out | `facts()` and `command()` in [sim.py](sim.py) |
| what the commanders are told | `brief()` and `look()` in [commander.py](commander.py) |
| how an order is read from the odds | `ask()` and `likely()` in [commander.py](commander.py) |
| the trash talk | `LINES` and `react()` in [commander.py](commander.py) |
| a match from start to end | `play_round()` in [server.py](server.py) |
| the driver at work, in a few lines | `Driver` in [server.py](server.py) |
| proof that the rules are kept | [check.py](check.py) |
