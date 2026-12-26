# Turing Tanks

[![Self-check](https://img.shields.io/github/actions/workflow/status/RoeliiG/turing-tanks/check.yml?branch=main&style=flat-square&label=self-check)](https://github.com/RoeliiG/turing-tanks/actions/workflows/check.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-f6bd27?style=flat-square)](LICENSE)
[![Python 3.11 or newer](https://img.shields.io/badge/python-3.11%2B-1238c8?style=flat-square)](https://www.python.org)

**Four language models fight each other in a tank arena, live, on one laptop.** The big ones write the tactics, the small ones give the orders, and a neural network that taught itself to drive presses the keys. No cloud, no graphics card.

![Thirteen seconds of a recorded match in the open field. A laser, a gatling, a bomb and a missile strike within three seconds, three of the four tanks blow up, and each of them has something to say about it.](docs/img/hero.gif)

*Thirteen seconds of a real match. What the tanks say on their cards is their own.*

**[Watch a match in your browser](https://roeliig.github.io/turing-tanks/)** (nothing to install) &nbsp;·&nbsp; [Quick start](#quick-start) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [What went wrong](LESSONS.md) &nbsp;·&nbsp; [Contributing](CONTRIBUTING.md)

## What is this?

An experiment: can language models that fit on a laptop play a real-time game? Not by steering. By the time a model has read what is going on and said "left!", the shell has hit. So every tank has a team of three, and each of them works at its own speed:

- **The coach** is a big language model. Before the match it writes the tactics, a handful of rules like "If my weapon is the laser: snipe at the closest enemy." It tests them in hundreds of practice rounds, reads how it went, and writes better ones.
- **The commander** is a small language model of the same family. During the match it reads a few lines about the battle, about every two seconds, and says which of its coach's rules counts now.
- **The driver** is a tiny neural network. Ten times a second it decides about the keys. It goes where the order sends it, but it dodges, aims and fires on its own. Nobody showed it how. It learned that by playing against itself.

The driver is the same in all four tanks. So whatever one of them does differently comes from its language models.

<img src="docs/img/team.svg" width="440" alt="Coach, commander and driver of one tank. The coach, a big language model, writes the rules before the match and tries them out in hundreds of practice rounds. The commander, a small language model, reads a few lines of text and says which rule counts now. The driver, a small neural network, gets 199 numbers from the arena and decides about the keys ten times a second. In two seconds a shell crosses four and a half cells.">

[HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains all of this step by step, also to readers who have never heard of a neural network.

## What you can do with it

- **Watch four ways to play.** Qwen3, Gemma 3, Llama 3.2 and DeepSeek-R1 each follow tactics of their own. Their cards show live how sure each commander is about every rule, and where it ignores its coach.
- **Look through a tank's eyes.** X-ray shows the road it is taking, where a shot would go right now, the ways out it weighs when a shell is coming, and its neural network at work.
- **Take the wheel.** Drive one of the tanks yourself. The language model stays in command and gives the orders to you.
- **Go back in time.** Put drivers with less practice into all four tanks, down to one that has never driven before.
- **Read the trash talk.** Whoever is hit, or wins, says something about it, and nobody writes these lines for them. GEMMA, gunned down by LLAMA: *"You are just another dead tank trying to make this game."*
- **Make your own.** Train a new driver, have new tactics written, or let other language models compete. All the tools are here.

![A person at the wheel of DEEPSEEK's tank. The order stands on the floor in big letters: DEEPSEEK orders, snipe LLAMA! LLAMA's laser comes off two walls and passes right beside the tank.](docs/img/drive.png)

*You drive, DEEPSEEK gives the orders. LLAMA's laser has just missed you, off two walls.*

The arena changes every round, from an open field to a few walls to a maze. Every tank fires a shell a second and has one strong weapon, dealt out anew every round:

![The four strong weapons. A laser lights up its line across the arena, a gatling sprays a stream of bullets, a missile trails smoke on its way to somebody, and a bomb bursts into twelve splinters.](docs/img/weapons.png)

## Quick start

You need about 5 GB of free memory, 4 GB of disk space, and one of these two:

**[Docker](https://www.docker.com).** One command, and everything else comes along:

```
docker run --rm -p 127.0.0.1:4177:4177 -v turing-tanks:/models ghcr.io/roeliig/turing-tanks
```

**[Python](https://www.python.org) 3.11 or newer and [Ollama](https://ollama.com) 0.12.11 or newer**, the free program that runs the language models:

```
git clone https://github.com/RoeliiG/turing-tanks
cd turing-tanks
pip install -r requirements.txt
python server.py
```

Then the game is at http://localhost:4177. It stops when you close the terminal or press `Ctrl+C`.

On the first start it downloads the four small language models, 3.3 GB in all. You don't have to wait for that. The match begins at once, and until its commander is there, a driver goes for the nearest enemy. When all four are in command, the score starts at zero. From then on nothing needs the internet.

- **With Docker:** the models stay in a volume for the next time, and `docker volume rm turing-tanks` deletes them. Docker can't use the graphics chip of a Mac, so the second way should be faster there.
- **With Python:** the very first start takes about half a minute longer, because the rules are turned into fast machine code. On Windows you can also double-click `start.bat`.

Tested with all four models on Windows 11 and Ubuntu, and with Docker on Ubuntu, on normal PCs and on ARM. Nobody has tried it on a Mac yet.

| Key | What it does |
|---|---|
| click on a card | follow that tank |
| `X` | X-ray on or off |
| `Enter` | take the wheel of the tank you follow, and hand it back (so does `Esc`) |
| `W` `A` `S` `D` or arrows, `Space` | drive and fire, while you have the wheel |
| `M`, `F`, `P` | sound, full screen, pause |

<details>
<summary>Something doesn't work?</summary>

| What you see | What to do |
|---|---|
| "Ollama is not installed" or "Ollama ... is too old" | Get the newest one from [ollama.com](https://ollama.com) and start the game again. |
| A model "can't join" | Mostly there is too little free memory, or no internet for the first download. Close other programs and start the game again. The other tanks play on meanwhile. Docker Desktop gets only half of the computer's memory, unless you change that in its settings. |
| `pip` cannot install Numba | A brand-new Python version is often too new for it. Take the one before. |
| `pip` says "externally managed environment" | Make a virtual environment first: `python3 -m venv .venv`, then `source .venv/bin/activate`. |
| Orders come slowly, or the picture stutters | The four models need the processor. Close whatever else is busy, and plug the laptop in. |

Anything else? Please [open an issue](https://github.com/RoeliiG/turing-tanks/issues).

</details>

## Which model wins?

| Team | Rounds won | Follows its coach | Coach | Commander |
|---|---|---|---|---|
| **QWEN**, red | **24.7%** | 89% | Qwen3 4B | [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) by Alibaba |
| **DEEPSEEK**, purple | 23.9% | 70% | DeepSeek-R1 8B | [DeepSeek-R1 1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) by DeepSeek |
| **LLAMA**, green | 21.2% | 98% | Llama 3.2 3B | [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) by Meta |
| **GEMMA**, blue | 20.5% | 76% | Gemma 3 4B | [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-it) by Google |

The number in a name says roughly how many billion weights a model has. "Rounds won" comes from [a league of 57,330 rounds](HOW_IT_WORKS.md#which-team-wins), and one in ten has no winner.

**Do the coaches know what they are doing?** A fifth coach rolls dice, as a yardstick. On average, written tactics win 21.5% of their practice rounds and random ones 15.5%. But if you roll nine times and keep the best, you are as good as three of the four. [The whole story](HOW_IT_WORKS.md#better-than-chance)

**This is not a benchmark.** It shows which team plays this one game better, and by how little. It says nothing about how good the models are at anything else.

## In numbers

- **292 million** moves of practice made the driver what it is. That is 338 days at the wheel, done in about ten hours on the four processor cores of a laptop.
- **370,186** numbers are the whole driver. They take up one and a half megabytes.
- **93%** of the shells that are fired straight at it from up to two and a half cells away miss it. A tank that stands still gets away from 13%.
- **0.1 to 0.6 seconds** is what an order from a language model takes, without a graphics card.
- **35** sets of tactics were written by the coaches, and each was tested in about 600 rounds.
- **No** libraries are on the page. One HTML file draws everything and makes every sound.

## Make your own

```
python train.py 60             # one more hour of practice for the driver
python train.py 180 --new      # a new driver from random numbers, replaces driver.npz and drivers/
python coach.py 1              # the coaches write new tactics and test them (downloads another 13 GB)
python coach.py drill          # the commanders learn the best tactics of their coaches
python coach.py league         # about 57,000 rounds between the four teams
python record.py 6             # records six rounds of a running game for the web page
python check.py                # checks that the rules still hold, after changing them
```

`train.py` also needs PyTorch (`pip install torch`). How to let another language model compete is in [CONTRIBUTING.md](CONTRIBUTING.md#recipes).

## What is where

| File | What is in it |
|---|---|
| [HOW_IT_WORKS.md](HOW_IT_WORKS.md) | the whole project explained, from the rules to the neural network |
| [LESSONS.md](LESSONS.md) | thirteen things that went wrong, and what they taught |
| [CONTRIBUTING.md](CONTRIBUTING.md) | how to work on the code |
| [sim.py](sim.py) | the rules, the senses of the driver and the points it learns from |
| [server.py](server.py) | runs a match and streams it to the page |
| [Dockerfile](Dockerfile) | puts the game and Ollama into one image |
| [docs/index.html](docs/index.html) | the page |
| [commander.py](commander.py) | what the commanders read, and how their answer becomes an order |
| [coach.py](coach.py), [coaches.json](coaches.json) | the coaches and their practice, and everything they wrote |
| [tactics.py](tactics.py), [tactics.json](tactics.json) | the language of the tactics, and the ones they play by |
| [train.py](train.py) | the training of the driver |
| [driver.npz](driver.npz), [drivers/](drivers) | the driver, and others with less practice for the time machine |
| [record.py](record.py), [check.py](check.py) | records a match for the web page, and the self-check of the rules |

## Contributing

Bug reports, ideas and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how the code is organised and what belongs together.

## License

The code, the texts, the pictures and the trained driver are published under the [MIT License](LICENSE): use them for whatever you like, as long as you keep the notice.

Not covered by it:

- **The language models** are not part of this repository or of the Docker image. Ollama downloads them, and each comes with its own terms: Qwen3 ([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)), DeepSeek-R1 ([MIT](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/LICENSE)), Gemma 3 ([Gemma Terms of Use](https://ai.google.dev/gemma/terms)), Llama 3.2 ([Llama 3.2 Community License](https://www.llama.com/llama3_2/license/)). **Built with Llama.**
- **Ollama**, which the Docker image brings along, has its own [MIT License](docs/OLLAMA_LICENSE.txt).
- **The fonts** are [Kanit](https://github.com/cadsondemak/kanit) by Cadson Demak and [Barlow Semi Condensed](https://github.com/jpt/barlow) by Jeremy Tribby, both under the [SIL Open Font License](docs/OFL.txt).

## Credits

- [AZ](https://www.y8.com/games/az), a browser game on y8.com, was the starting point. How the tanks drive, how shells bounce and what the weapons do was measured from recordings of it. Turing Tanks is not connected to AZ and contains none of its code, graphics or sounds.
- [Ollama](https://github.com/ollama/ollama) runs the models, [Numba](https://numba.pydata.org) makes the rules fast, [PyTorch](https://pytorch.org) did the training.
