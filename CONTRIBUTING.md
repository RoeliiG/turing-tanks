# Contributing to Turing Tanks

Bug reports, ideas and pull requests are welcome. If you plan something bigger, please open an issue first, so nobody works for nothing.

[HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains the whole project. This page is about the code: how to set it up, how it is organised, and what you have to change together.

## Set up

```
git clone https://github.com/RoeliiG/turing-tanks
cd turing-tanks
pip install -r requirements.txt
python check.py      # checks the rules of the game, ends with "ok: ..."
python server.py     # the game, at http://localhost:4177
```

There is no build step. After a change to `sim.py`, the first run takes about half a minute longer, because Numba compiles it again.

You don't need Ollama to work on the arena, the drivers or the page. Without it the match runs all the same, and every driver goes for its nearest enemy.

## Before you open a pull request

- **`python check.py` has to pass.** GitHub runs it for every pull request, on Linux and Windows.
- **A new or changed rule needs an assertion in `check.py`** that fails without your change.
- **If you changed the page**, look at it in Chrome and in Firefox, on a desktop and at phone width (390 px). It is one HTML file without libraries, and it should stay that way. The look is sharp-edged on purpose: no rounded corners.
- **If you changed the tactics, a model or the driver**, say how you measured that it got better. A single match proves nothing, because luck decides many rounds. `python coach.py league` plays about 57,000.
- Keep it to one topic.

## How the code is organised

<img src="docs/img/system.svg" width="560" alt="Before the match, train.py teaches the driver by self-play and writes driver.npz, and coach.py has four big language models write tactics, tests them in practice rounds and writes tactics.json. During the match, server.py runs the game 30 times a second with the rules in sim.py. It sends 30 frames a second to the page and gets the keys of a person back. It sends short reports to Ollama, which runs the four small language models, and gets the odds of each rule back.">

**`sim.py`** is the game itself: the rules, what a driver senses, and the points it learns from. Everything else uses it. `train.py` runs 256 games side by side, `coach.py` too, and `server.py` runs one in real time. So the match on the screen follows exactly the rules that the driver learned.

**`server.py`** has one game loop, one thread per commander, and one per open page.

- `lock` guards the arena and everything the threads share. `turn` lets one language model think at a time, because four at once are slower, every one of them. Trash talk waits in the same queue.
- The page gets JSON messages over server-sent events: `hello`, `round`, `frame` (30 a second), `mind` (an order), `line` (trash talk), `over`, `driver` (another network took over) and `setup`.
- The page sends two things back: `/driver/<moves>` puts another network into all four tanks, and `/drive` carries the keys of a person at the wheel. The server only listens to its own page.
- While no page is open, the match stands still and no model is asked anything. The Pause button simply closes the connection.
- The next arena is laid out as soon as a round is over, so the commanders can study it during the replay. `state['plan']` is the round they think about, `state['round']` the one on the page. A round then holds its first frame until the orders are in (`READY`).

**`docs/index.html`** is the whole page. It draws a few frames behind the newest one, so a late one never shows, and keeps the last seconds for the replay. It lives in `docs/` because GitHub Pages serves that folder, so its addresses must stay relative. Where no server answers, it plays the recorded match in `docs/match.json.gz`: the same messages, with time stamps.

**`Dockerfile`** puts the game and Ollama into one image. After every push to `main`, GitHub builds it for normal PCs and for ARM, plays in it until a model has given an order, and only then publishes it.

**`coach.py`** and **`tactics.py`** are about the tactics, **`commander.py`** about what the small models read and how their answers become orders.

## What belongs together

| If you change ... | ... you also have to |
|---|---|
| what a driver senses (`observe()`), the meaning of the keys in `tick()`, the number of tanks or the size of the arena | bring the mirror tables `FLIP` and `SIGN` in `train.py` up to date and train a new driver with `python train.py 180 --new`. The trained networks only understand the senses they grew up with. The 16 senses for bank shots must stay the last ones, because the page draws them. |
| any other rule in `sim.py` | give the driver some practice under the new rule: `python train.py 60`. `foretell()` predicts where a shot will go and has to agree with `fly()`, which moves it. `check.py` compares the two. |
| the conditions or orders of the tactics (`facts()`, `command()`) | change `IF`, `DO` and `orders()` in `tactics.py`, and `WHEN` and `THEN` on the page. Then have new tactics written: `coaches.json` and `tactics.json` store the numbers. |
| the tactics, a commander's model, or the text it reads | run `python coach.py drill` and then `python coach.py league`, in this order. The first finds the best examples for every commander and measures its mistakes, the second plays with these mistakes. Both write to `tactics.json`, which is all that `server.py` knows about the tactics. |
| the numbers of the weapons (`NONE` to `BLOWN`) | change `WEAPONS` and `HITS` in `commander.py` and the top of the script on the page. |
| the size of a tank, a shell, a wall or a blast | change it on the page too. |
| the messages of `server.py`, or the senses | record a new match for the website: `python record.py 6`, while the game is running. |
| `THINK_EVERY`, or how fast the models are | measure `LATE` and the pause between two orders in `advance()` again. They copy the pace of the real commanders. |
| the files that a match needs | name a new one in the `Dockerfile` too. |
| the name of a tank | change it in `SCENE` and `LINES` in `commander.py` and in `COACHES` in `coach.py` too. |

## Recipes

**Try another small model as a commander.** Change its line in `ROSTER` in `commander.py`. Any [Ollama model](https://ollama.com/library) works, and so does a GGUF file from Hugging Face (`hf.co/<user>/<repo>:<quant>`). Then run `drill` and `league` as above.

**Try another big model as a coach.** Change it in `COACHES` in `coach.py` and run `python coach.py 1` for one session of writing and practice, then `drill` and `league`.

## Intended, not broken

These come from [AZ](https://www.y8.com/games/az), the game this one started from, and were measured from recordings of it:

- Touching a wall cancels the whole move. Tanks don't slide along walls, they have to back off. The gun is fixed to the hull. Tanks drive through each other.
- Shells bounce like light off a mirror, last ten seconds, and also destroy the tank that fired them.
- A round goes on for three seconds after the last kill, and the winner can still be caught.

These were added, and every one of them solved a problem ([the stories behind them](LESSONS.md#about-rules)):

- The arena goes from an open field to a few walls to a maze, then starts over.
- Every tank has one strong weapon, all four different, dealt anew every round. The loading times in `CHARGE` balance them: each should win about a quarter of the rounds.
- A tank may not open fire while its order is to hide, whoever drives. In return its weapon loads three times as fast (`HASTE`).
- A laser lights up its line for 0.4 seconds before it burns.
- A destroyed tank takes along everybody within `BLAST` cells, unless there is a wall in between.
- A driver notices a shot only after a third of a second (`REACT`). This and the points in `progress()` keep the tanks from fighting at arm's length.
- In practice, a round without a winner counts as lost for everybody. Otherwise the best plan is to hide until the others have destroyed each other.
- Nothing may depend on a tank's number. Distances by road are whole cells, so ties are common, and `way()` settles them by the straight line.

## Working with very small language models

What has turned out to be true for models with about a billion weights:

- **They follow examples, not instructions.** So `brief()` in `commander.py` is not a chat but a text to carry on.
- **They cannot compare numbers in a list.** The program does that and hands them the result ("Closest enemy: LLAMA").
- **Single words matter.** They mixed up "charging" and "charged", but not "empty" and "loaded".
- **They have favourite numbers.** Every number has a weight that takes this out. `weigh()` in `coach.py` finds the weights, and they only fit these rules with these examples.
- **Which examples they get matters more than how many.** `drill` tries ten sets for each commander.
- **An order is a single token**, the number of a rule. More than nine rules would need two.
- **The start of the text must stay the same**, or Ollama reads all of it again for every order. Whatever changes goes to the end.

## Ollama

The server starts an Ollama of its own on port 11500, because the desktop app keeps only three models loaded. Both share one folder of models: delete one there, and it is gone for every program. `start_ollama()` in `server.py` has the settings and the reasons for them. Every request has to ask for the same `num_ctx` and `num_thread`, or Ollama loads the model all over again. While `train.py` is running, the models hardly get a turn, so don't judge a match by that.

## License

By contributing, you agree that your work is published under the [MIT License](LICENSE) of this project.
