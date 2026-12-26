# Turing Tanks

Four language models fight each other in a tank arena. The big ones write the tactics, the small ones give the orders, and a neural network that taught itself to drive presses the keys. All of it runs on one laptop, without the internet and without a graphics card.

![Thirteen seconds of a recorded match in the open field. A laser, a gatling, a bomb and a missile strike within three seconds, three of the four tanks blow up, and each of them has something to say about it.](docs/img/hero.gif)

*Thirteen seconds of a real match. QWEN's laser misses, DEEPSEEK's bomb gets QWEN, GEMMA's gatling gets LLAMA, and LLAMA's missile still finds DEEPSEEK when LLAMA itself is already gone. What they say on their cards is their own.*

**[Watch a recorded match in your browser](https://roeliig.github.io/turing-tanks/)** &nbsp;·&nbsp; [How it works, explained without jargon](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Run it yourself](#run-it-yourself)

## A coach, a commander and a driver

Language models think slowly on a laptop, and a shell crosses the whole arena in under five seconds. Nobody can steer a tank like that. So every tank has a team of three:

- **The coach** is the big version of a language model. Before the match it writes the tactics: a handful of rules like "If my weapon is the laser: snipe at the closest enemy." Its tank plays hundreds of practice rounds by them, the coach reads how it went, and writes new ones.
- **The commander** is the small version of the same model. During the match it reads a few lines about the battle, every two seconds, and says which of its coach's rules counts now.
- **The driver** is a small neural network. Ten times a second it presses the keys: it goes where the rule sends it, and it dodges, aims and fires on its own. Nobody showed it how. It practised for over 290 million moves and got points for what worked.

The driver is the same in all four tanks. So whatever one of them does differently comes from its language model.

<img src="docs/img/team.svg" width="560" alt="Coach, commander and driver of one tank. The coach, a big language model, writes the rules before the match and tries them out in hundreds of practice rounds. The commander, a small language model, reads a few lines of text and says which rule counts now. The driver, a small neural network, gets 199 numbers from the arena and decides about the keys ten times a second. In two seconds a shell crosses four and a half cells.">

## The arena

**It builds up.** The first round is in an open field, the second one between a few walls, the third one in a maze. Then it starts over.

![The three arenas side by side: an open field, a few walls, and a maze.](docs/img/arenas.png)

**Everybody has shells**, one a second. They bounce off the walls, and they get whoever is in the way, also the tank that fired them. On top of that, every tank has one strong weapon. All four are different, and every round deals them out anew:

![The four strong weapons. A laser lights up its line across the arena, a gatling sprays a stream of bullets, a missile trails smoke on its way to somebody, and a bomb bursts into twelve splinters.](docs/img/weapons.png)

| Weapon | Loads in | What it does |
|---|---|---|
| Laser | 12 s | Lights up its line for 0.4 seconds, then burns everything on it, around corners too |
| Gatling | 5 s | 15 fast bullets in one second |
| Missile | 4 s | Flies straight for two seconds, then hunts whoever is nearest. That can be the tank that fired it |
| Bomb | 12 s | Bursts into 12 splinters when you press fire again |

**Hiding pays.** While a tank hides it may not shoot, but its strong weapon loads three times as fast.

**Tanks blow up.** Whoever is within a cell and a half goes with them. Getting too close is a bad idea.

## The four teams

| Tank | Coach | Commander | Obeys its coach | Rounds won |
|---|---|---|---|---|
| **QWEN**, red | Qwen3 4B | [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) by Alibaba, 0.52 GB | 89% | 24.7% |
| **GEMMA**, blue | Gemma 3 4B | [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-it) by Google, 0.81 GB | 76% | 20.5% |
| **LLAMA**, green | Llama 3.2 3B | [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) by Meta, 0.81 GB | 98% | 21.2% |
| **DEEPSEEK**, purple | DeepSeek-R1 8B | [DeepSeek-R1 1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) by DeepSeek, 1.12 GB | 70% | 23.9% |

The number in a name says roughly how many billion weights a model has. "Obeys its coach" says how often the small model wants what the big one does, in all the situations that came up in 900 rounds of practice. "Rounds won" comes from [a league of 57,330 rounds](HOW_IT_WORKS.md#who-wins), and one in ten has no winner.

### What the coaches came up with

| Coach | Its tactics |
|---|---|
| **QWEN** | 1. If only one enemy is left and my weapon is loaded: rush the closest enemy.<br>2. If all three enemies are left and my weapon is loaded: snipe at the closest enemy.<br>3. If the closest enemy is near: hide.<br>4. Otherwise: snipe at the closest enemy. |
| **GEMMA** | 1. If my weapon is the missile and the closest enemy is near: snipe at the closest enemy.<br>2. If my weapon is loaded and the closest enemy is near: rush the closest enemy.<br>3. If the weapon of the closest enemy is empty and my weapon is loaded: snipe at the closest enemy.<br>4. If my weapon is empty and the closest enemy is near: hide.<br>5. If all three enemies are left and my weapon is empty: hide.<br>6. Otherwise: rush the closest enemy. |
| **LLAMA** | 1. If the closest enemy is far and my weapon is the laser: snipe at the closest enemy.<br>2. If my weapon is empty and the closest enemy is near: hide.<br>3. If the closest enemy is near and my weapon is loaded: snipe at the closest enemy.<br>4. Otherwise: rush the closest enemy. |
| **DEEPSEEK** | 1. If my weapon is empty and the closest enemy is near: hide.<br>2. If my weapon is loaded and the closest enemy is near: rush the closest enemy.<br>3. If only one enemy is left and my weapon is loaded: snipe at the closest enemy.<br>4. If all three enemies are left and my weapon is loaded: snipe at the closest enemy.<br>5. If my weapon is empty and the weapon of the closest enemy is empty: hide.<br>6. Otherwise: rush the closest enemy. |

Do the coaches know what they are doing? A fifth one rolls dice, as a yardstick. On average, written tactics win 21.5% of their practice rounds and rolled ones 15.5%. But if you roll nine times and keep the best, you are as good as three of the four. [The whole story.](HOW_IT_WORKS.md#are-they-any-good)

They also talk. Whoever is hit, or wins, says something about it, and nobody writes these lines for them. From test matches:

> **QWEN**, after shooting itself: "I know the problem is there but I don't know how to fix it."
>
> **LLAMA**, after running into its own bullets: "I'm on target now... of your ego!"
>
> **GEMMA**, gunned down by LLAMA: "You are just another dead tank trying to make this game."
>
> **LLAMA**, caught by a missile: "You will be sleeping with an empty stomach soon."
>
> **QWEN**, after winning: "No matter what you do, LLAMA is on fire."

## What there is to see

- **Three arenas and four weapons.** The best plan for the laser in an open field is a bad one for the bomb in a maze.
- **Four ways to play.** Every card shows the tactics of its coach, how sure the commander is about each rule, and where it ignores its coach.
- **Shots around the corner.** Shells bounce off walls, and the drivers have learned to use that. 14% of their kills come off a wall.
- **X-ray.** See what a tank sees: the road it is taking, where a shot would go right now, in which directions one would reach somebody, the nine ways out it weighs when a shell is coming, the report its commander is reading, and the neural network at work.
- **Take the wheel.** Drive one of the tanks yourself. Its language model stays in command and gives the orders to you, in big letters on the floor. Beside your keys you see what the network would have pressed.
- **A time machine.** Put drivers with 0, half a million, 1, 2, 4 or 10 million moves of practice into all four tanks and watch what they can do by then. At 0 they mostly shoot themselves.
- **Slow motion.** After every round, the last kill once more. Meanwhile the commanders already study the next arena.

![A person at the wheel of DEEPSEEK's tank. The order stands on the floor in big letters: DEEPSEEK orders, snipe LLAMA! LLAMA's laser comes off two walls and passes right beside the tank.](docs/img/drive.png)

*You drive, DEEPSEEK gives the orders. LLAMA's laser has just missed you, off two walls. The curved lines are ways out, and a cross means: not that way.*

![A maze, two tanks left. QWEN and LLAMA have shot themselves. QWEN says: I know the problem is there but I don't know how to fix it.](docs/img/untrained.png)

*The same four teams, but the drivers have never practised. QWEN has just shot itself, for the 13th time.*

## Run it yourself

You need Windows, about 5 GB of free memory, [Python](https://www.python.org) and [Ollama](https://ollama.com) 0.12.11 or newer, the free program that runs the language models. Then, in the folder of this project:

```
pip install numpy numba
python server.py
```

or double-click `start.bat`. The game opens in a window of its own, at http://localhost:4177.

The very first start prepares the rules for about half a minute and downloads the four small models, 3.3 GB in all. You don't have to wait for the download: the match begins at once, and until its commander is there, a driver goes for the nearest enemy. From then on nothing needs the internet. The big models are not needed to play, because the tactics they wrote are part of this project.

Made and tested on Windows 11 with Python 3.13. It has a way to run on macOS and Linux too, but that is untested.

| Key | What it does |
|---|---|
| click on a card | follow that tank |
| `X` | X-ray on or off |
| `Enter` | take the wheel of the tank you follow, and hand it back (so does `Esc`) |
| `W` `A` `S` `D` or arrows, `Space` | drive and fire, while you have the wheel |
| `M`, `F`, `P` | sound, full screen, pause |

And if you want to take it further (only `train.py` needs `pip install torch` as well):

```
python train.py 60             # one more hour of practice for the driver
python train.py 180 --new      # three hours from random numbers to a new driver, replaces driver.npz and drivers/
python coach.py 1              # the coaches write new tactics and try them out (another 13 GB)
python coach.py drill          # the commanders learn the best tactics of their coaches
python coach.py league         # about 57,000 rounds between the four teams
python check.py                # checks that the rules still hold, after changing them
```

## How it was made, in numbers

- **Practice:** 292 million moves, which is 338 days at the wheel without a break.
- **Time for that:** about ten hours on the four processor cores of the laptop.
- **A driver:** 370,186 numbers, one and a half megabytes.
- **Dodging:** the driver gets away from 93% of the shells that are fired straight at it from up to two and a half cells away. A tank that stands still gets away from 13%. The last night of training paid off: it is hit only half as often as before.
- **An order** takes 0.1 to 0.6 seconds, depending on the model. Every commander gives one about every two seconds.
- **The coaches:** 35 tactics, each tried out in about 1,200 rounds of practice. Coming up with one took between 60 seconds and 2 minutes.
- **The page:** one HTML file, no framework, no libraries. Every sound is made on the spot.

<img src="docs/img/learning.svg" width="560" alt="How good the driver was after how much practice: strength in chess points, where random keys are worth 0. A driver from scratch climbs to 780 in ten million moves. The driver of the game had 203 million moves behind it when the new rules came. It began the night at 700 and ended it at 920, after 292 million.">

What went wrong on the way is the best part of the story: tanks that rammed each other, a laser that nobody could escape, six models without an idea, a commander with a favourite number, and coaches that were no better than dice. [Read it here.](HOW_IT_WORKS.md#what-went-wrong-and-what-it-taught)

## What it is not

- **Not a benchmark.** It shows which team plays this game better, and a single round depends a lot on luck. It says nothing about chess, poems or your homework.
- **Not a language model that drives.** The coaches write rules, and the commanders choose among them. Everything that happens faster than that is the driver.
- **Not learning while you watch.** Practice and training are over. The language models themselves were not trained for this at all; they are used as published.
- **Not a cloud service.** After the download, nothing leaves the computer.

## What is where

| File | What is in it |
|---|---|
| [HOW_IT_WORKS.md](HOW_IT_WORKS.md) | the whole project explained for people who have never heard of a neural network |
| [sim.py](sim.py) | the rules, the senses of the drivers and the points they learn from |
| [train.py](train.py) | the training of the driver |
| [coach.py](coach.py), [coaches.json](coaches.json) | the coaches and their practice, and everything they wrote |
| [tactics.py](tactics.py), [tactics.json](tactics.json) | the language of the tactics, and the ones they play by |
| [driver.npz](driver.npz), [drivers/](drivers) | the driver, and others with less practice for the time machine |
| [commander.py](commander.py) | what the commanders are told, and how an order is read from their answer |
| [server.py](server.py) | runs a match and streams it to the page |
| [docs/index.html](docs/index.html) | the page |
| [record.py](record.py) | records a match, for the version that runs in the browser alone |
| [check.py](check.py) | checks that the rules hold, also against the numbers measured in the original |

## Credits

- It began as a copy of [AZ](https://www.y8.com/games/az), a browser game on y8.com. How the tanks drive, how shells bounce and what the weapons do was measured from recordings of it. The arenas, the loading weapons and the exploding tanks are our own. This project is not connected to AZ and contains none of its code, graphics or sounds.
- The language models are not part of this repository. Ollama downloads them, and each comes with its own terms: Qwen3 ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)), DeepSeek-R1 ([MIT](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/LICENSE)), Gemma 3 ([Gemma Terms of Use](https://ai.google.dev/gemma/terms)), Llama 3.2 ([Llama 3.2 Community License](https://www.llama.com/llama3_2/license/)).
- **Built with Llama.**
- [Ollama](https://github.com/ollama/ollama) runs the models, [Numba](https://numba.pydata.org) makes the rules fast, [PyTorch](https://pytorch.org) did the training.
- The fonts are [Kanit](https://github.com/cadsondemak/kanit) by Cadson Demak and [Barlow Semi Condensed](https://github.com/jpt/barlow) by Jeremy Tribby, both under the [SIL Open Font License](docs/OFL.txt).
