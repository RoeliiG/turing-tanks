# Turing Tanks

Four language models fight each other in a tank maze. The big ones write the tactics, the small ones give the orders, and a neural network that taught itself to drive presses the keys. All of it runs on one laptop, without the internet and without a graphics card.

![Four tanks fight in a maze, with their orders and tactics beside it. LLAMA drives to a crate, picks up a laser and hits GEMMA with it off a wall](docs/img/hero.gif)

*LLAMA's coach says attack. LLAMA wants the laser instead, and gets GEMMA with it around the corner.*

**[Watch a recorded match in your browser](https://roeliig.github.io/turing-tanks/)** &nbsp;·&nbsp; [How it works, explained without jargon](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Run it yourself](#run-it-yourself)

## A coach, a commander and a driver

Language models think slowly on a laptop, and a shell crosses the maze in under five seconds. Nobody can steer a tank like that. So every tank has a team of three:

- **The coach** is the big version of a language model. Before the match it writes the tactics: a handful of rules like "If my gun is empty and the closest enemy is near: hide." Its tank plays hundreds of practice rounds by them, the coach reads how it went, and writes new ones.
- **The commander** is the small version of the same model. During the match it reads a few lines about the battle, every two seconds, and says which of its coach's rules counts now.
- **The driver** is a small neural network. Ten times a second it presses the keys: it goes where the rule sends it, and it dodges, aims and fires on its own. Nobody showed it how. It practised for over 200 million moves and got points for what worked.

The driver is the same in all four tanks. So whatever one of them does differently comes from its language model.

<img src="docs/img/team.svg" width="560" alt="Coach, commander and driver of one tank. The coach, a big language model, writes the rules before the match and tries them out in hundreds of practice rounds. The commander, a small language model, reads a few lines of text and says which rule counts now. The driver, a small neural network, gets 188 numbers from the maze and decides about the keys ten times a second. In two seconds a shell crosses four and a half cells.">

## The four teams

| Tank | Coach | Commander | Obeys its coach | Rounds won |
|---|---|---|---|---|
| **QWEN**, red | Qwen3 4B | [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) by Alibaba, 0.52 GB | 92% | 21.4% |
| **GEMMA**, blue | Gemma 3 4B | [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-it) by Google, 0.81 GB | 97% | 23.5% |
| **LLAMA**, green | Llama 3.2 3B | [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) by Meta, 0.81 GB | 78% | 20.8% |
| **DEEPSEEK**, purple | DeepSeek-R1 8B | [DeepSeek-R1 1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) by DeepSeek, 1.12 GB | 76% | 24.8% |

The number in a name says roughly how many billion weights a model has. "Obeys its coach" says how often the small model wants what the big one does, in all the situations that came up in 1,200 rounds of practice. "Rounds won" comes from [a league of 72,266 rounds](HOW_IT_WORKS.md#who-wins), and one round in ten has no winner.

### What the coaches came up with

| | |
|---|---|
| **QWEN** | 1. If my gun is empty and the closest enemy can shoot: hide.<br>2. If my gun is empty and a weapon is nearby: get the closest weapon.<br>3. Otherwise: attack the closest enemy. |
| **GEMMA** | 1. If my gun is empty and a weapon is nearby: get the closest weapon.<br>2. If my gun is empty: hide.<br>3. Otherwise: attack the closest enemy. |
| **LLAMA** | 1. If a weapon is nearby and the closest enemy is far: get the closest weapon.<br>2. If my gun is empty and the closest enemy can shoot: hide.<br>3. Otherwise: attack the closest enemy. |
| **DEEPSEEK** | 1. If my gun is empty and the closest enemy can shoot: hide.<br>2. If only one enemy is left: attack the closest enemy.<br>3. If the closest enemy is far: hide.<br>4. Otherwise: attack the closest enemy. |

Is that any good? To find out, there was a fifth coach: dice. They rolled as many tactics as the others wrote, and played the same practice rounds. The result is sobering. All four coaches beat a tank that only ever attacks, but only DEEPSEEK did better than dice usually do. [The whole story.](HOW_IT_WORKS.md#are-they-any-good)

They also talk. Whoever is hit, or wins, says something about it, and nobody writes these lines for them. From test matches:

> **GEMMA:** You're a glorified toaster, QWEN.
>
> **LLAMA:** We just wanted some pizza in this maze.
>
> **QWEN:** I don't know where my bomb is.

## What there is to see

- **Four ways to play.** Every card shows the tactics of its coach, how sure the commander is about each rule, and where it ignores its coach.
- **Shots around the corner.** Shells bounce off walls, and the drivers have learned to use that. 9% of their kills come off a wall.
- **X-ray.** See what a tank sees: the road it is taking, where a shot would go right now, in which directions one would reach somebody, the nine ways out it weighs when a shell is coming, the report its commander is reading, and the neural network at work.
- **Take the wheel.** Drive one of the tanks yourself. Its language model stays in command and gives the orders to you, in big letters on the floor. Beside your keys you see what the network would have pressed.
- **A time machine.** Put drivers with 0, half a million, 1, 2, 4 or 10 million moves of practice into all four tanks and watch what they can do by then. At 0 they mostly shoot themselves.
- **Slow motion.** After every round, the last kill once more. Meanwhile the commanders already study the next maze.

![DEEPSEEK's order, attack GEMMA, stands in big letters on the floor of the maze, and a dotted line shows the way there](docs/img/drive.png)

*At the wheel: DEEPSEEK gives the orders, and the driver is you.*

![LLAMA and DEEPSEEK have shot themselves. LLAMA says: I am the greatest tank of all time, in the army's dictionary.](docs/img/untrained.png)

*The time machine at 0 moves. LLAMA has just shot itself.*

## Run it yourself

You need Windows, about 5 GB of free memory, [Python](https://www.python.org) and [Ollama](https://ollama.com), the free program that runs the language models. Then, in the folder of this project:

```
pip install numpy numba
python server.py
```

or double-click `start.bat`. The game opens in a window of its own, at http://localhost:4177.

The very first start prepares the rules for about half a minute and downloads the four models, 3.3 GB in all. The coaches are not among them: their tactics are part of this project. You don't have to wait for that: the match begins at once, and until its commander is there, a driver goes for the nearest enemy. From then on nothing needs the internet.

Made and tested on Windows 11 with Python 3.13. It has a way to run on macOS and Linux too, but that is untested.

| Key | What it does |
|---|---|
| click on a card | follow that tank |
| `X` | X-ray on or off |
| `Enter` | take the wheel of the tank you follow, and hand it back (so does `Esc`) |
| `W` `A` `S` `D` or arrows, `Space` | drive and fire, while you have the wheel |
| `M`, `F`, `P` | sound, full screen, pause |

To train a driver of your own, `pip install torch` as well:

```
python train.py 180            # three hours from random numbers to a new driver, replaces driver.npz
python train.py 60 --resume    # one more hour for the driver you have
python coach.py 1              # one more session in which the coaches and the dice write tactics and practise (needs another 13 GB)
python coach.py drill          # the commanders learn the best tactics of their coach
python coach.py league         # thousands of rounds between the four, with the mistakes that each commander makes
python check.py                # checks that the rules still hold, after changing them
```

## How it was made, in numbers

- **Practice:** 203 million moves, which is 234 days at the wheel without a break.
- **Time for that:** about 5 hours on the four processor cores of the laptop.
- **A driver:** 116,746 numbers, half a megabyte.
- **Dodging:** the driver survives 93% of the shells aimed at it, a parked tank 11%.
- **An order** takes 0.1 to 0.4 seconds, depending on the model. Every commander gives one about every two seconds.
- **The coaches:** 52 tactics, each tried out in 700 to 3,700 rounds of practice. Coming up with one took between 10 seconds and three minutes.
- **The page:** one HTML file, no framework, no libraries. Every sound is made on the spot.

<img src="docs/img/learning.svg" width="560" alt="How good the driver was after how much practice: from 0 points with random keys to 600 after 10 million moves and 850 after 203 million">

What went wrong on the way is the best part of the story: tanks that rammed each other, a seat that won too often, six models without an idea, and coaches that lost to dice. [Read it here.](HOW_IT_WORKS.md#what-went-wrong-and-what-it-taught)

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
| [check.py](check.py) | checks the rules against the numbers measured in the original |

## Credits

- The rules are those of [AZ](https://www.y8.com/games/az), a browser game on y8.com, measured from recordings of it. This project is not connected to AZ and contains none of its code, graphics or sounds.
- The language models are not part of this repository. Ollama downloads them, and each comes with its own terms: Qwen3 ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)), DeepSeek-R1 ([MIT](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/LICENSE)), Gemma 3 ([Gemma Terms of Use](https://ai.google.dev/gemma/terms)), Llama 3.2 ([Llama 3.2 Community License](https://www.llama.com/llama3_2/license/)).
- **Built with Llama.**
- [Ollama](https://github.com/ollama/ollama) runs the models, [Numba](https://numba.pydata.org) makes the rules fast, [PyTorch](https://pytorch.org) did the training.
- The fonts are [Kanit](https://github.com/cadsondemak/kanit) by Cadson Demak and [Barlow Semi Condensed](https://github.com/jpt/barlow) by Jeremy Tribby, both under the [SIL Open Font License](docs/OFL.txt).
