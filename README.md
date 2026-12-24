# Turing Tanks

Six small language models fight each other in a tank maze. They give the orders, and a neural network that taught itself to drive presses the keys. All of it runs on one laptop, without the internet and without a graphics card.

![Six tanks fighting in a maze, with the orders of their language models beside it](docs/img/hero.gif)

**[Watch a recorded match in your browser](https://roeliig.github.io/turing-tanks/)** &nbsp;·&nbsp; [How it works, explained without jargon](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Run it yourself](#run-it-yourself)

## Two brains in every tank

Six language models share one laptop, so each of them gets a word in only every two to three seconds. In two seconds a shell crosses four and a half cells of the maze. Nobody can steer a tank like that, but you can command one.

- **The commander** is a language model. When it has its turn, it reads a report of four lines and gives one order: attack this tank, get that weapon, or hide.
- **The driver** is a small neural network. Ten times a second it presses the keys: it drives where the order sends it, and it dodges, aims and fires on its own. Nobody showed it how. It practised against itself for over 200 million moves and got points for what worked.

All six tanks have the same driver. The only difference between them is who gives the orders.

<img src="docs/img/two-brains.svg" width="480" alt="The commander, a language model, reads a report of four lines and gives one order every two to three seconds. The driver, a small neural network, gets 220 numbers from the maze and decides about the keys ten times a second. In two seconds there is one order and twenty decisions, while a shell crosses four and a half cells.">

## The six commanders

| Tank | Language model | Right orders | Rounds won |
|---|---|---|---|
| **QWEN**, red | [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) by Alibaba, 0.52 GB | 100% | 5 |
| **GEMMA**, blue | [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-it) by Google, 0.81 GB | 82% | 3 |
| **LLAMA**, green | [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) by Meta, 0.81 GB | 83% | 8 |
| **DEEPSEEK**, purple | [DeepSeek-R1 1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) by DeepSeek, 1.12 GB | 88% | 1 |
| **FALCON**, orange | [Falcon-H1 0.5B](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct-GGUF) by the Technology Innovation Institute in Abu Dhabi, 0.31 GB | 83% | 3 |
| **MINICPM**, teal | [MiniCPM5 1B](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF) by OpenBMB, 0.69 GB | 90% | 3 |

The number in a name says roughly how many billion weights a model has. "Right orders" is a test with 60 situations the models had never seen, many of them traps: how often did they do what their rules ask for? Such a figure can be off by ten points. "Rounds won" is one match over 27 rounds, four of which nobody survived, and mostly shows how much luck there is in a round.

They also talk. Whoever is hit, or wins, says something about it, and nobody writes these lines for them. From test matches:

> **GEMMA:** You're a glorified toaster, QWEN.
>
> **FALCON:** As an AI Language Model, you have no reaction to my shots.
>
> **LLAMA:** We just wanted some pizza in this maze.

## What there is to see

- **Shots around the corner.** Shells bounce off walls, and the drivers have learned to use that. 7% of their kills come off a wall.
- **X-ray.** See what a tank sees: the road it is taking, where a shot would go right now, in which directions one would reach somebody, the nine ways out it weighs when a shell is coming, the report its commander is reading, and its neural network at work.
- **Take the wheel.** Drive one of the tanks yourself. Its language model stays in command and gives the orders to you, in big letters on the floor. Beside your keys you see what the network would have pressed.
- **A time machine.** Put drivers with 0, half a million, 1, 2, 4 or 10 million moves of practice into all six tanks and watch what they can do by then. At 0 they mostly shoot themselves.
- **Slow motion.** After every round, the last kill once more. Meanwhile the commanders already study the next maze.

![DEEPSEEK's order, attack FALCON, stands in big letters on the floor of the maze, and a dotted line shows the way there](docs/img/drive.png)

*At the wheel: DEEPSEEK gives the orders, and the driver is you.*

![Two tanks have shot themselves. One of them says: At least I don't try to kill myself like my opponents.](docs/img/untrained.png)

*The time machine at 0 moves. LLAMA has just shot itself.*

## Run it yourself

You need Windows, about 7 GB of free memory, [Python](https://www.python.org) and [Ollama](https://ollama.com), the free program that runs the language models. Then, in the folder of this project:

```
pip install numpy numba
python server.py
```

or double-click `start.bat`. The game opens in a window of its own, at http://localhost:4177.

The very first start prepares the rules for about half a minute and downloads the six models, 4.3 GB in all. You don't have to wait for that: the match begins at once, and until its commander is there, a driver goes for the nearest enemy. From then on nothing needs the internet.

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
python check.py                # checks that the rules still hold, after changing them
```

## How it was made, in numbers

- **Practice:** 203 million moves, which is 234 days at the wheel without a break.
- **Time for that:** about 5 hours on the four processor cores of the laptop.
- **The driver:** 124,938 numbers, half a megabyte.
- **Dodging:** the driver survives 93% of the shells aimed at it, a parked tank 11%.
- **An order** takes about 0.7 seconds (median) with the game on the screen.
- **Audition:** ten more models applied for the last two seats, with 135 test questions each. FALCON and MINICPM got them.
- **The page:** one HTML file, no framework, no libraries. Every sound is made on the spot.

<img src="docs/img/learning.svg" width="560" alt="How good the driver was after how much practice: from 0 points with random keys to 600 after 10 million moves and 850 after 203 million">

What went wrong on the way is the best part of the story: tanks that rammed each other, a seat that won too often, six models that only slowed each other down. [Read it here.](HOW_IT_WORKS.md#what-went-wrong-and-what-it-taught)

## What it is not

- **Not a benchmark.** All six commanders get the same three rules, and a round depends a lot on luck. A win here does not make a language model the better one.
- **Not a language model that drives.** The commanders choose between a handful of orders. Everything that happens faster than that is the driver.
- **Not learning while you watch.** The training is over. The language models were not trained for this at all; they are used as published.
- **Not a cloud service.** After the download, nothing leaves the computer.

## What is where

| File | What is in it |
|---|---|
| [HOW_IT_WORKS.md](HOW_IT_WORKS.md) | the whole project explained for people who have never heard of a neural network |
| [sim.py](sim.py) | the rules, the senses of the drivers and the points they learn from |
| [train.py](train.py) | the training |
| [driver.npz](driver.npz), [drivers/](drivers) | the trained driver, and drivers with less practice for the time machine |
| [commander.py](commander.py) | what the language models are told, and how an order is read from their answer |
| [server.py](server.py) | runs a match and streams it to the page |
| [docs/index.html](docs/index.html) | the page |
| [record.py](record.py) | records a match, for the version that runs in the browser alone |
| [check.py](check.py) | checks the rules against the numbers measured in the original |

## Credits

- The rules are those of [AZ](https://www.y8.com/games/az), a browser game on y8.com, measured from recordings of it. This project is not connected to AZ and contains none of its code, graphics or sounds.
- The language models are not part of this repository. Ollama downloads them, and each comes with its own terms: Qwen3 and MiniCPM5 ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)), DeepSeek-R1 ([MIT](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/LICENSE)), Gemma 3 ([Gemma Terms of Use](https://ai.google.dev/gemma/terms)), Llama 3.2 ([Llama 3.2 Community License](https://www.llama.com/llama3_2/license/)), Falcon-H1 ([Falcon LLM License](https://falconllm.tii.ae/falcon-terms-and-conditions.html)).
- **Built with Llama.** FALCON is built using Falcon LLM technology from the Technology Innovation Institute.
- [Ollama](https://github.com/ollama/ollama) runs the models, [Numba](https://numba.pydata.org) makes the rules fast, [PyTorch](https://pytorch.org) did the training.
- The fonts are [Kanit](https://github.com/cadsondemak/kanit) by Cadson Demak and [Barlow Semi Condensed](https://github.com/jpt/barlow) by Jeremy Tribby, both under the [SIL Open Font License](docs/OFL.txt).
