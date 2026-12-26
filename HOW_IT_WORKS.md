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

Four tanks hunt each other through an arena that changes every round. Each one belongs to a family of language models, the kind of program behind today's chatbots: QWEN, GEMMA, LLAMA and DEEPSEEK. And each one has a team of three.

The **coach** is a big version of the model. It works before the match only. It writes the tactics, a handful of rules like "If my weapon is the laser: snipe at the closest enemy." The tank then plays hundreds of practice rounds by them. The coach reads how it went and writes new ones. In the end the best ones count.

The **commander** is a small version of the same model, small enough that all four run on one laptop during the match. It reads a short report about the battle and says which of its coach's rules counts now. An answer usually takes it less than half a second, but the four share the laptop with the game, so each has its turn only every two seconds.

In two seconds a shell crosses four and a half cells, almost half the arena. No commander could ever steer out of the way in time. That is the job of the **driver**: a small neural network that looks at the battle ten times a second and presses the keys. Nobody programmed it to aim, to dodge or to shoot off a wall. It began by pressing random keys, got points when things went well, lost points when they didn't, and practised for over 290 million moves. The rest it worked out on its own.

The game is the same for all four tanks, and so is the driver. Whatever one of them does differently comes from its language model.

## The game

It began as a copy. [AZ](https://www.y8.com/games/az) is a browser game in which three tanks chase each other through a maze. How its tanks drive and how its shells bounce was measured from recordings instead of guessed, and that has stayed:

- **Driving.** Two cells a second forwards, a little over one in reverse. The gun is fixed to the hull, so to aim you have to turn the whole tank.
- **Walls.** Touch one and you stop dead. There is no sliding along it: back off or turn away first.
- **A shell has no friends.** It flies only a little faster than a tank drives, bounces off walls like light off a mirror and vanishes after ten seconds. If yours comes back off a wall, it gets you too.
- **Winning.** The last tank standing wins, but the round runs on for three more seconds. If the winner is caught by a shell that is still in the air, nobody wins.

The rest is our own, because the faithful copy [was not much fun to watch](#too-close-to-be-fun):

- **Three arenas in turn.** The first round is in an open field of 10 by 6 cells, the second one between a few walls, the third one in a maze. Then it starts over. The walls stand somewhere else every time.
- **A shell a second.** In AZ a tank has only one shell in the air and has to wait until it is gone.
- **A strong weapon for everybody.** It fires once and then has to load again. All four tanks have different ones, and every round deals them out anew.
- **Hiding pays.** While a tank hides it may not shoot, but its strong weapon loads three times as fast. [Without that, nobody ever did it](#one-answer-to-everything).
- **Tanks blow up.** Whoever is within a cell and a half goes with them, unless there is a wall in between. One blast can set off the next.

![The three arenas side by side: an open field, a few walls, and a maze.](docs/img/arenas.png)

![The four strong weapons. A laser lights up its line across the arena, a gatling sprays a stream of bullets, a missile trails smoke on its way to somebody, and a bomb bursts into twelve splinters.](docs/img/weapons.png)

| Weapon | Loads in | What it does |
|---|---|---|
| Laser | 12 s | Lights up its line for 0.4 seconds, and until then its tank cannot turn. Then it hits everything on that line at once, bounces included. |
| Gatling | 5 s | Spins up for 0.4 seconds, then fires 15 small, fast bullets in one second. |
| Missile | 4 s | Flies straight for two seconds, then hunts whoever is nearest by road. That can be the tank that fired it. |
| Bomb | 12 s | Flies like a shell until you press fire again. Then it bursts into 12 splinters. |

## Why every tank has a team

Imagine a shell coming at you from two cells away. It arrives in less than a second.

A language model, though, has its turn only every two seconds. By the time it says "left!", there is nothing left to steer.

The first version of this game had no driver. The tanks moved in turns, like pieces on a board, because everybody had to wait for the slowest model. It worked, and it was no fun at all. (It is still in the history of this repository, under the tag `turn-based-version`.)

So the language models got a different job, and there are two of them for every tank, because thinking well and answering fast don't go together on a laptop. The big one takes one to two minutes for an answer. It is good enough to come up with a plan, and far too slow for a match. The small one usually answers in less than half a second. It is fast enough for a match, but [it has no plan of its own](#six-models-and-no-idea).

It works like a football team. The coach writes the plays before the game. On the field somebody looks at what is going on and calls the play that fits. And the legs do the running without being told how to run.

<img src="docs/img/team.svg" width="560" alt="Coach, commander and driver of one tank. The coach, a big language model, writes the rules before the match and tries them out in hundreds of practice rounds. The commander, a small language model, reads a few lines of text and says which rule counts now. The driver, a small neural network, gets 199 numbers from the arena and decides about the keys ten times a second. In two seconds a shell crosses four and a half cells.">

If a shell comes, the driver dodges first, whatever the order says. If another enemy rolls in front of the gun on the way, it fires. Only one thing it may not do on its own: open fire while its order is to hide. That way the tactics really count.

And if the first order hasn't come yet, or an order has become pointless because the target is already gone? Then the driver goes for the nearest enemy until the next one arrives.

## The coach: tactics from a language model

### What it gets to read

A page about the game and its job. It knows nothing else: no recording, no picture, no tip. This is part of it:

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

There are twelve conditions to choose from, such as "my weapon is empty", "the closest enemy is near" or "my weapon is the laser", and three orders: rush the closest enemy, snipe at it from three to four cells away, or hide. A rule is one or two conditions and an order. That sounds like very little, but there are [many millions of ways](#how-many-tactics-are-there) to fill a page with them.

The coach cannot write anything that is not a rule. A language model writes [one small piece of text after another](#a-machine-that-guesses-how-a-text-goes-on), and at every step the program only lets it choose among the pieces that still lead to a proper rule.

### Practice

Then the tactics are put to the test: about 600 rounds of the real game, without a picture. The opponents are a few sparring partners and the best tactics that the other coaches have come up with so far. Before a coach writes the next ones, it reads two things. The first is a scouting report. In thousands of rounds, tanks have tried out every order in every situation, and the report says which one won most and which one least. The second is how its own best tactics did, rule by rule. This is from the last one for DEEPSEEK:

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

It writes down what it thinks about that, and then its next tactics. After three sessions, the best ones it ever had went into the match. They are tidied up first, without changing a single order, because coaches like to write three rules in a row that all say the same.

### What they came up with

| QWEN | GEMMA |
|---|---|
| 1. If only one enemy is left and my weapon is loaded: rush the closest enemy.<br>2. If all three enemies are left and my weapon is loaded: snipe at the closest enemy.<br>3. If the closest enemy is near: hide.<br>4. Otherwise: snipe at the closest enemy. | 1. If my weapon is the missile and the closest enemy is near: snipe at the closest enemy.<br>2. If my weapon is loaded and the closest enemy is near: rush the closest enemy.<br>3. If the weapon of the closest enemy is empty and my weapon is loaded: snipe at the closest enemy.<br>4. If my weapon is empty and the closest enemy is near: hide.<br>5. If all three enemies are left and my weapon is empty: hide.<br>6. Otherwise: rush the closest enemy. |

| LLAMA | DEEPSEEK |
|---|---|
| 1. If the closest enemy is far and my weapon is the laser: snipe at the closest enemy.<br>2. If my weapon is empty and the closest enemy is near: hide.<br>3. If the closest enemy is near and my weapon is loaded: snipe at the closest enemy.<br>4. Otherwise: rush the closest enemy. | 1. If my weapon is empty and the closest enemy is near: hide.<br>2. If my weapon is loaded and the closest enemy is near: rush the closest enemy.<br>3. If only one enemy is left and my weapon is loaded: snipe at the closest enemy.<br>4. If all three enemies are left and my weapon is loaded: snipe at the closest enemy.<br>5. If my weapon is empty and the weapon of the closest enemy is empty: hide.<br>6. Otherwise: rush the closest enemy. |

They don't play alike. QWEN is the careful one: it shoots from afar and pulls back as soon as somebody comes near. GEMMA picks its moment: while the enemy's weapon is empty it shoots from afar, and up close it only attacks when its own is loaded. LLAMA is the bold one: it drives up to the enemy, unless it has the laser, and only thinks again when it is there. DEEPSEEK hits and runs: it attacks with a loaded weapon and hides with an empty one.

What they write about it sounds like a coach, too. LLAMA, for example: "Focus on maximizing accuracy and range, while minimizing the risk of being caught with an empty weapon." Right below stood the rule for exactly that.

### Are they any good?

Anybody can write rules. So there is a fifth coach, and it rolls dice. It gets as many tries as the others, its tactics go through the same practice, and its best ones count too. A coach that can't beat the dice hasn't understood anything.

On average, clearly. The 35 pages that the four coaches wrote won 21.5% of their practice rounds, the nine rolled ones 15.5%.

But only the best page of each goes into the match, and there the dice nearly catch up. These are the best ones, each in about 7,000 new rounds:

| The best tactics of | Rounds won |
|---|---|
| QWEN | 24.3% |
| DEEPSEEK | 22.9% |
| the dice | 22.9% |
| GEMMA | 22.7% |
| LLAMA | 22.0% |

Give or take one point. So the coaches understand something about this game. It isn't much, and nine lucky rolls are nearly as good.

How can dice be any good at this? Because the practice does the real work. If you try a dozen things and keep the best one, you get far without understanding anything. That is no trick, by the way. It is how [the driver learned](#how-the-driver-learned) to drive.

### How many tactics are there?

One or two out of twelve conditions and one of three orders make 234 different rules, and one that always counts makes three more. That gives 237 × 237 = 56,169 ways to write two rules in a row, and more than 177 million million ways to write six. Trying them all out is not an option. You need an idea, or luck.

## The commander: getting an order out of a text

### A machine that guesses how a text goes on

A language model has read an enormous amount of text and learned one thing from it: guessing what comes next. Give it "Once upon a", and it is nearly sure that "time" follows. It writes by guessing one small piece of text after another. Such a piece is called a **token**, and it is often a word or a part of one.

That is all it does. Everything a chatbot can do grows out of it. And it means there is a neat way to get an order out of a language model: hand it a text in which the next word can only be an order.

### The text

Every question begins with the same page: what the job is, the rules of its coach, and 24 worked examples. It starts like this:

```
You command a tank in a maze battle against three other tanks. Your driver steers, dodges and
shoots. You choose what the driver goes for.
These are the rules of your coach. The first one that fits counts.
1. If the closest enemy is far and my weapon is the laser: snipe at the closest enemy.
2. If my weapon is empty and the closest enemy is near: hide.
3. If the closest enemy is near and my weapon is loaded: snipe at the closest enemy.
4. Otherwise: rush the closest enemy.

My missile: empty
Closest enemy: DEEPSEEK, near
Rule #2: hide

My missile: loaded
Closest enemy: QWEN, near
Rule #3: snipe at the closest enemy
...
```

After the examples comes the report about the battle as it is right now. It only has the lines that these rules ask about. This one is from a real match of LLAMA:

```
My gatling: loaded
Closest enemy: GEMMA, far
Rule #
```

And there the text stops, in the middle of a line. The model can't help it: it carries on, with a number.

### The odds

A language model never has just one next word in mind. It has odds for every word it knows, and the program looks at those. For the report above, LLAMA gave:

| The next word | What it means | Odds |
|---|---|---|
| 1 | snipe GEMMA | 12% |
| 2 | hide | 16% |
| 3 | snipe GEMMA | 34% |
| 4 | rush GEMMA | 38% |

So the tank rushes GEMMA. That is what its coach wants, but it was close: rule 3 is for an enemy that is near, and this one was far away. The bars on the cards in the game are exactly these numbers, new for every order. One thing has already been taken out of them: such a small model has [a favourite number](#the-favourite-number).

Reading the odds is quicker than waiting for a written answer, because a single token is enough. And the model never gets the chance to ramble.

### Does it obey?

Not always. It is a very small model, and reading three or four lines and drawing the right conclusion is work for it. After its practice, every commander was asked about all the situations that had come up in 900 practice rounds. LLAMA did what its coach wanted in 98% of them, QWEN in 89%, GEMMA in 76% and DEEPSEEK in 70%. That says something about the pages, too. LLAMA has to tell 48 situations apart, QWEN 144, and with the six rules of GEMMA and DEEPSEEK there are 288.

You can watch that. When a commander wants something else than its coach, its card says so, and at the bottom stands how often it has obeyed so far. That is part of the contest too: good tactics are worth little when nobody follows them.

To try out another model, change one line in `commander.py` and let it practise with `python coach.py drill`.

### Who wins?

A single round depends a lot on luck. To see which team plays best you need thousands, and at normal speed 57,330 of them take 2.6 weeks. So there is a league without language models. The tanks play by the tactics of the four coaches, and each of them makes the mistakes that its commander made in the test, just as often. That takes 27 minutes.

| Team | Rounds won | Others destroyed in a round |
|---|---|---|
| QWEN | 24.7% | 0.60 |
| DEEPSEEK | 23.9% | 0.61 |
| LLAMA | 21.2% | 0.68 |
| GEMMA | 20.5% | 0.68 |

Give or take 0.4 points.

QWEN wins, just ahead of DEEPSEEK. These two seldom drive up to anybody: QWEN shoots from afar 71% of the time, and DEEPSEEK spends nearly half of it hiding. LLAMA and GEMMA are rushing somebody about half of the time. They destroy more tanks that way, but the last one standing wins, not the one with the most kills.

LLAMA also shows that obeying isn't everything. Its commander does almost exactly what its coach wants, and it still only comes third. DEEPSEEK's commander has the most trouble with its rules and comes in second.

### Trash talk

When a tank is hit, and when it wins, its commander gets another text to carry on. A sentence to set the scene, a few examples of what tanks say, and then the news: `GEMMA lost. QWEN shot GEMMA off a wall. GEMMA says: "`

Whatever comes next is what you read on the card. Nobody writes these lines. The program only drops what breaks off in the middle or was said a moment ago, and lets the model try again. A few that really came up in test matches:

> **QWEN**, after shooting itself: "I know the problem is there but I don't know how to fix it."
>
> **LLAMA**, after running into its own bullets: "I'm on target now... of your ego!"
>
> **GEMMA**, gunned down by LLAMA: "You are just another dead tank trying to make this game."
>
> **LLAMA**, caught by a missile: "You will be sleeping with an empty stomach soon."
>
> **QWEN**, after winning: "No matter what you do, LLAMA is on fire."

And sometimes a very small model loses the thread completely:

> DEEPSEEK: Lattice point... Lattice point! Lattice point! Lattice point!

## The driver: what a neural network is

### Numbers in, keys out

A neural network is a calculation. Numbers go in, numbers come out. What is special about it is that nobody writes the calculation down. It has a great many small adjusting screws, and they get turned, bit by bit, until the numbers that come out are useful.

Ten times a second, the driver gets 199 numbers. They are its senses, and all it knows of the world. Three of them, as an example:

- `0.5` The next wall straight ahead is one and a half cells away.
- `1` My gun is loaded.
- `0.375` If I keep driving forwards, a shell will hit me in 0.3 seconds.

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

The driver doesn't see the picture you see. The game does a lot of calculating for it, such as where every shell will be in a moment. What to make of these numbers is left to the network. Nobody tells it that `0.375` is bad news.

### One neuron

<img src="docs/img/neuron.svg" width="560" alt="One neuron with three inputs. A shell is coming, 0.9, times its weight 2. A wall is behind me, 0.5, times minus 1. My gun is loaded, 1, times 0.2. The neuron adds up 1.8 minus 0.5 plus 0.2, which makes 1.5, and squashes that to 0.9.">

A neuron is a tiny adding machine. It takes some numbers, multiplies each one by a **weight**, adds everything up, and squashes the sum so that it ends up between −1 and 1.

The weight says how much an input counts. A big weight means "this matters". A weight below zero means "this speaks against it". A weight of zero means "I don't care". The neuron in the picture has an opinion, something like "back up, now!". A shell on its way speaks for that. A wall behind the tank speaks against it. Whether the gun is loaded hardly matters.

The numbers in the picture are made up to be easy. In the real driver, a neuron has 199 lines coming in, and nobody chose what it should stand for.

### All of them

<img src="docs/img/network.svg" width="560" alt="The whole driver. At the top the 199 senses, below them two rows of 512 neurons, at the bottom ten answers in three groups: forward or back, left or right, fire or not. The lines are the strongest signals behind the keys it is pressing.">

Every small square is one number: bright when it is above zero, sand-coloured when it is below. The lines are the strongest signals behind the keys. The game shows this live, in the dark strip below the arena.

512 of these neurons look at the 199 senses. Another 512 look at the results of the first row. Ten outputs look at the second row. Everything is connected to everything in the row before, which makes 199 × 512 + 512 × 512 + 512 × 10 lines, and every line has a weight of its own. Add one more number per neuron, a kind of head start, and you get **370,186 numbers**.

That is the whole driver. It takes up one and a half megabytes, less than a photo on your phone.

The ten outputs form three groups, and in each group the highest one gets its way:

- forward, back, or neither
- left, right, a tap to the left, a tap to the right, or straight on
- fire, or don't

A tap turns the tank by 8 degrees instead of 25. That is what aiming takes.

A language model is a neural network too, by the way, only a far bigger one of a different build. The smallest commander, QWEN, has about 750 million weights. That is two thousand times as many as a driver has.

## How the driver learned

A new driver starts with random weights, and that is how it drives. In its first moves, two out of three tanks that die have shot themselves, and a round is over after five seconds.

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
| You are the last one standing | +1.5 |
| You get killed | −1.5 |
| ... when your order was to hide | −2 |
| ... by your own shot | −2.5 |
| You get someone | +0.2 at arm's length, up to +1.5 from two cells away or more |
| ... after one or two bounces | 0.3 more per bounce |
| ... and it was the one you were told to attack | half as much again |
| Your order is to rush, and you get one cell closer (only until you are two cells away) | +0.12 |
| Your order is to snipe, and you get one cell closer to the right distance, three and a half cells | +0.12 |
| Your order is to hide, and the nearest enemy is one cell farther away | +0.12 |
| You drive into a shot although there was a better way out | up to −0.1 each time |
| Time runs out and more than one tank is left | −0.5 |
| Touching a wall, standing still, jerking at the keys, firing a shell | a tiny minus, 0.01 or 0.015 each time |

Everything you see the drivers do comes out of this table. "Aim" isn't in it. Hitting pays, so it learned to aim. Hitting around a corner pays a little more, so it learned to use the walls. Only with dodging it gets a little help: a hit comes too late to tell it which of the last twenty moves was the wrong one.

### Its own opponent

Whom does it practise against? Itself. All tanks are driven by the same network, so the opposition gets better exactly as fast as it does.

That has a catch: a network that only plays its newest self can forget how to beat simple tricks. So in a quarter of the games, half of the tanks are driven by an older copy. And half of the time the network is shown its own moves in a mirror. What works to the left works to the right as well, so every round teaches it twice as much.

There are no language models in training. They would be far too slow. The orders are drawn at random, and the driver learns to follow whatever it is told.

### How much practice

One move is a tenth of a second at the keys. 292 million moves are 338 days of driving without a break. The laptop got through that in about ten hours, because it plays 256 games at once and doesn't have to draw any of them.

The game changed three times on the way, and the driver never had to start all over. After 121 million moves it grew from four tanks to six, so the driver got a bigger brain: more senses and more neurons, connected with weights of zero. Zero means "I don't care", so on its first day the bigger network drove exactly like the small one. Then it learned to use its new parts. When the game went back to four tanks, the senses for the two farthest enemies were simply cut out. It didn't mind: a tank that isn't there looks just like one that has already been hit.

And when the arenas and the weapons came, the same trick worked once more. After 203 million moves it got twice as many neurons in each row and new senses for what is coming, and then it had one long last night of practice.

### One driver for all

All four tanks have the very same driver. That is on purpose. If each had its own, nobody could tell whether a tank wins because of its language model or because of the network at the keys. This way, whatever differs comes from the coach and the commander.

### Go back in time

<img src="docs/img/learning.svg" width="560" alt="How good the driver was after how much practice: strength in chess points, where random keys are worth 0. A driver from scratch climbs to 780 in ten million moves. The driver of the game had 203 million moves behind it when the new rules came. It began the night at 700 and ended it at 920, after 292 million.">

On the left is a driver that starts from nothing. The first half million moves bring the most, and they take the laptop less than two minutes: it shoots itself half as often and starts to get out of the way. After that, every step up takes about twice as long as the one before.

On the right is the driver of the game. It had 203 million moves behind it when the new rules came, but nearly all of that was practice for a different game, in a maze and with a single shell. A beginner with ten million moves under the new rules was better. One night later it is the other way round. The new driver gets away from 93% of the shells that are fired straight at it, while a tank that stands still gets away from 13%. And if it meets its old self, it wins 8 of 10 rounds and is hit only half as often.

You can watch this happen: the time machine in the game puts drivers with less practice into all four tanks, from none at all to ten million moves. The orders stay as good as ever. The driving does not.

## What went wrong, and what it taught

Most of the work was seeing something odd and finding out why. Fourteen examples.

### Six models, and no idea

For a while there were six tanks, with six language models and one driver for all. Every model got the same three rules. It looked great. Then somebody watched it and asked: if they all have the same driver and the same rules, how can I tell which model plays better?

You couldn't. So the rules had to go, and every model should decide for itself. It was tested before anything was built, and it failed. In 50 situations, nearly all six wanted to attack the closest enemy whatever the report said. And with other examples in front of it, LLAMA gave the same order as before in only 18% of them. That is no opinion. That is an echo of the examples.

The next idea: a bigger version of each model decides what its driver gets points for, and so shapes its character. A trial with six made-up characters, from a daredevil to a coward, ran for 20 minutes. All of them still drove much the same.

The third idea held. With one and the same driver, the best of 128 rolled tactics won 25 of 100 rounds and the worst 9. So tactics do matter, and big language models can write them. That is where the coaches come from. Two of the six models had to leave, because four teams that play well are better than six that don't.

*Lesson: test the idea before you build it. Two out of three were wrong.*

### The coaches and the dice

At first a coach only read how many rounds its tactics had won. It threw them away and wrote new ones, every time. LLAMA went from 23 to 25 to 27% in three sessions, and that looked a lot like learning.

It wasn't. After a few hundred rounds, luck alone is good for three points up or down. In the next attempt it was the dice that came to 25%. So the coaches got more to work with. First the numbers for every single rule: nothing changed. Then they were asked to change only one thing at a time, and one of them proposed the same three changes over and over. Then they got the scouting report. It says in plain numbers that hiding pays while all three enemies are left. Only GEMMA took that up, and only for an empty gun. It is the very rule with which the dice won.

The numbers were the problem. Even a big language model finds it hard to pick the best one out of a table. So for the new arenas the report comes in plain sentences, the clearest result first: "If my weapon is the missile, the best is: snipe at the closest enemy (won 27% of the rounds). Second best: rush the closest enemy (16%). Worst: hide (5%)." In a first comparison, what the coaches wrote after reading a table won as often as the dice, 18%. What they wrote after reading sentences won 21%. In the last night, with that report and the final rules, the gap was wider still: 21.5% for 35 written pages, 15.5% for nine rolled ones.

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

### Too close to be fun

The copy of AZ was finished. It worked, and it was a little dull. The coaches had found out that attacking pays, so four tanks drove up to each other and fired. Three out of four hits came from less than two cells away.

The first idea was an open field and a shell a second. It was tried out before anything was built for good, and it didn't help: still 72%. If the shortest way is the best one, four clever tanks will all take it.

So the game itself had to make distance pay. Every tank got a strong weapon of its own that has to load. Tanks blow up and take along whoever is too close. And there is an order for it now: snipe. With that, the share of hits from under two cells fell from 74 to 25%, and a third of them came from three and a half cells or more. After the last night of practice it was 21%, and the average hit came from 3.2 cells away.

*Lesson: if everybody plays in the same dull way, the players are not the problem. The rules are.*

### The laser that nobody could escape

Then one weapon spoiled it. More than a third of all tanks were killed by a laser, in the open and in the maze alike. A loaded one hits at once, along a line that nobody sees coming. A driver can't dodge what isn't there yet.

Now it warns. For 0.4 seconds its line lights up, and as long as it does the tank that fires it can't turn. That was enough: even a driver that had never practised with it lost only 13% of its tanks to lasers. It looks better, too.

*Lesson: a weapon is only interesting if there is something you can do about it.*

### The bomb that took over

In the middle of their last night of practice, the drivers found a trick. A bomb doesn't have to hit anybody. It is enough to fly it up to the other tank and burst it there: at arm's length, 24 splinters leave no gap. When the night began, the tank with the bomb won 13% of the rounds. Two hours later it was 34%, and more than a third of all tanks died of splinters.

The obvious cure is to let the bomb load for longer. With twice the time it still won 32%. Splinters that fly only half as far? 35%. The one thing that helped was fewer of them. Now there are 12, the bomb takes as long to load as the laser, and the drivers practised with it for the rest of the night. When the night was over, the laser won 19% of the rounds, the gatling 25%, the missile 22% and the bomb 22%.

*Lesson: turn one screw at a time and measure. The obvious one did next to nothing.*

### One answer to everything

A few hours later the scouting report for the coaches had become dull. Whatever the situation, it said: snipe. So QWEN wrote a page of tactics with six rules, one for every weapon and two more, and all six ended in "snipe at the closest enemy". That wasn't stupid. The report said so.

If one answer is always right, there is nothing to decide, and four coaches who do the best they can will all write the same. A tank simply had no reason to let go of the trigger. Now it has one: while it hides, its strong weapon loads three times as fast. The next report had something to say again. With an empty weapon, hiding wins as often as sniping, and rushing is the worst you can do. With a loaded one, rushing is nearly as good as sniping, and hiding is the worst by far.

*Lesson: a choice is only interesting if each answer is right some of the time.*

### The lucky seat

As a test, all four tanks of that time got the same driver and the same orders. Everyone should have won a quarter of the rounds. After 2,990 rounds, DEEPSEEK had won 28% of them and QWEN 23%.

The reason was a tie. When two enemies were equally far away, every tank picked the one that came first in the list, and the list began with QWEN and ended with DEEPSEEK. Everybody was hunting QWEN a little more than the others. Now the straight-line distance settles a tie. In the next 6,855 rounds, everyone won 25%, give or take half a point.

*Lesson: before you compare players, let identical ones compete. It has to be a draw.*

### Small models don't listen, they imitate

At first the models got a list of all enemies and weapons with their distances, and clear instructions on how to choose. In a test with about 40 real situations each, the four models gave the right order in only 16 to 29% of the cases. QWEN said "hide" every single time. The other three wanted a weapon in two cases out of three, though it was hardly ever right. Finding the smallest number in a list was too much for them.

So the program now does the comparing and hands over a finished role, "Closest enemy". The chat became a text to carry on. The examples became the real teachers, and they matter more than one would like: sets of examples that look equally good to a person made the difference between 79% and 91%. That is why every commander now tries out ten sets and keeps the one with which it makes the fewest mistakes.

Even single words count. When the strong weapons came, the report said "charged" or "charging". For a very small model that is nearly the same word, and it was right in only 54 to 79% of the cases. With "loaded" and "empty", QWEN and LLAMA made no mistake at all in the same test.

*Lesson: with small models, show, don't tell. And measure, because you can't see which examples are good.*

### The favourite number

With its first page of rules for the new arenas, GEMMA's commander did what its coach wanted in only 40% of all situations. The page had six rules. Rule 3 counts in one situation out of six, but in three out of four the answer was 3.

The odds told more than the answer. When rule 2 counted, the odds of the 2 did go up. They just couldn't catch up with the 3. Small models have favourite numbers, like people who are asked for one between 1 and 10. With other examples, GEMMA's favourite was a different one.

So now every number has a weight, and its odds are multiplied by that before the highest one wins. The weights are found by trying: the ones with which most orders are right. Not a word of the text has changed, and neither has the model. But GEMMA went from 40 to 76%, and it plays all of its rules.

*Lesson: a wrong answer doesn't mean that a model knows nothing. Look at what came second.*

### DEEPSEEK repeated itself

DEEPSEEK had found a favourite line. In one test it said "Real tanks do not need a laser" six times out of sixteen, even after it had been hit by a bomb.

The line was ours. For each occasion there were just two examples spoken by a tank called DEEPSEEK, and the model stuck to what it had supposedly said before. With more of them it even began to invent: "Real tanks do not need missiles, LLAMA." It still likes to quote itself, but no longer the same line every time.

*Lesson: a language model takes the text it is given for the truth, also about itself.*

### Everybody talked at once

In the days of the six tanks, all commanders thought at the same time at first. In their first real match an order took 1 to 2.4 seconds, depending on the model, and the first one of a round 3 to 8. One of them spoke up when half the round was over.

Four processor cores don't get more done because six models pull at them. Everyone just gets slower. So now they take turns: one thinks, the others wait. And while you watch the replay, the commanders already study the next maze, so most of the first orders are ready before the round begins.

With four of them, an order now takes between 0.1 and 0.6 seconds, even with the game on the screen.

*Lesson: a queue can be faster than a crowd.*

### The duel that never ended

Sometimes the last two tanks stood on both sides of a corner and waited. Each had learned that whoever comes round first gets shot. So nobody came, until time was up.

Two small things ended that. Standing still now costs a little in training. And in the game, the driver doesn't always take its first choice but, very rarely, its second. In one round out of a hundred the tanks waited until the end before that. Now it is one in five hundred.

*Lesson: two perfect players can be very boring. A pinch of chance helps.*

## How it fits on a laptop

All of this runs, and was trained, on one laptop with four processor cores, 16 GB of memory and no graphics card worth mentioning. What makes that possible:

- **Small models, packed tightly.** The commanders have between 0.75 and 1.8 billion weights each. Most of these are stored in 4 bits instead of 16, which costs a little precision and saves two thirds of the space. All four together take 3.3 GB on the disk and a good 4 GB of memory.
- **The big ones stay at home.** The coaches have 3 to 8 billion weights and need one to two minutes for one answer. They did their work before the match. What is left of them is a page of rules.
- **The long page is read only once.** The rules and examples are the same for every question. [Ollama](https://ollama.com), the program that runs the models, remembers how far it had read, so an order only costs the few new lines.
- **The game comes first.** Windows gives the models less priority than the game and the picture. If the processor is busy, an order comes a little later, but nothing stutters.
- **Compiled rules.** At its first start the game turns its rules from slow Python into fast machine code. That is what the first half minute is for.

The internet is needed once, to download the models. After that you can pull the plug.

## What you see on the screen

- **The cards** left and right of the arena, one per tank: the order, the tactics of the coach with the odds the commander gives each rule, wins, kills, how often it has obeyed, and how its team did in [the league](#who-wins). Click a card to follow that tank.
- **X-ray** (`X`): the dotted road to where the order sends the tank, the line a shot would take right now, small arrows for every direction in which one would reach somebody, and, when something is coming, the nine ways out it is weighing. A way that ends in a square is safe. A way that ends in a cross is not.
- **The dark strip**: on the left the very text the commander is reading, on the right the network at work.
- **The bar above a tank**: how far its strong weapon has loaded. It fills three times as fast while the tank hides.
- **The replay**: after a round, the last kill once more in slow motion, while the commanders study the next arena.
- **The start**: four tanks standing still for 1.5 seconds, or for up to 4 if an order is still missing.
- **Drive** (`Enter`): take the wheel of the tank you are following, with `W` `A` `S` `D` or the arrow keys and the space bar. Its language model now gives its orders to you, in big letters on the floor, and beside your keys you see what the network would have pressed. The same rules count for you: while the order is to hide, you can't open fire. `Enter` or `Esc` hands the wheel back.
- **The time machine**: drivers with less practice, [as above](#go-back-in-time).
- **Sound** (`M`), **full screen** (`F`) and **pause** (`P`).

## If somebody asks

**"So it's a chatbot playing a video game?"**
Half of it. The language model decides what to go for. The driving, dodging and shooting is done by a second, much smaller network that was trained for exactly this game.

**"What was trained here?"**
The driver, from random numbers, on the laptop. The language models were not trained. They are used as published. The coaches only read how their last tactics did, and the commanders only got examples.

**"Which model is the best?"**
At chess, at poems or at your homework? This game can't tell you. At commanding a tank it is QWEN, by a small lead: it won 24.7% of 57,330 rounds. A single round depends a lot on luck, so watch more than one.

**"Does it learn while I watch?"**
No. The training is finished. The network stays as it is while you watch, and the commanders remember nothing from one order to the next.

**"How do you know that it learned, and wasn't just programmed?"**
Use the time machine. It is the same program at every stage. Only the 370,186 numbers are different.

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
| **Cell** | One square of the arena, which is 10 by 6 of them. All distances and speeds are measured in cells. |

## Where to look in the code

| If you want to see ... | look at |
|---|---|
| the rules: driving, walls, shells, weapons | `tick()` in [sim.py](sim.py) |
| the 199 senses | `observe()` in [sim.py](sim.py) |
| the points | `advance()` and `progress()` in [sim.py](sim.py) |
| the training loop | `main()` in [train.py](train.py) |
| what the coaches are told | `BRIEF`, `scout()` and `ask()` in [coach.py](coach.py) |
| how a commander finds its examples and loses its favourite number | `learn()` and `weigh()` in [coach.py](coach.py) |
| how a rule is found and carried out | `facts()` and `command()` in [sim.py](sim.py) |
| what the commanders are told | `brief()` and `look()` in [commander.py](commander.py) |
| how an order is read from the odds | `ask()` in [commander.py](commander.py) |
| the trash talk | `LINES` and `react()` in [commander.py](commander.py) |
| a match from start to end | `play_round()` in [server.py](server.py) |
| the driver at work, in a few lines | `Driver` in [server.py](server.py) |
| proof that the rules are kept | [check.py](check.py) |
