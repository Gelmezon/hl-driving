# Learning to drive a Webots rover

The rover got around a single post on all 24 test runs. I put a second post on eight of those roads. It hit the second one eight times.

The clue was [this return statement](drivers/hl6.py#L111-L139). Once the rover finishes its first detour, `self.done` stays true for the rest of the drive. It keeps following the road and never calls the obstacle detector again. The second-post test came **after** reading the code.

![On Z00 the rover takes the same path around the first post. The second run stops at 6.48 metres.](data/Z00/path.svg)

The blue line follows the axle. The box marks the final footprint. Both plots use the same scale. [One-post trace](data/Z00/block.csv) · [Two-post trace](data/Z00/double.csv) · [40-second video](https://github.com/Gelmezon/hl-driving/releases/download/hl06/HL-Results-06.mp4) · [中文实验笔记](notes/zh.md)

## What changed after round 6?

I tried [classifying the task before editing the driver](system0/README.md). On the eight two-post roads above, three ordinary HL drivers finished 0 of 24 runs. Three drivers given a separate task interpretation finished 24 of 24. Move the posts closer and that advantage shrinks. By round 11 both groups finished 81 of 108 runs on the harder three-post layouts.

[Five paired experiments](system0/) · [中文记录](system0/README.zh.md) · [Videos and run records](https://github.com/Gelmezon/hl-driving/releases/tag/hl11)

## What did the model learn?

I wanted to see how far a language model could get with a simulator, a driving task and feedback from its own attempts. It started with the camera and motor interfaces, vehicle dimensions and scoring rules. It wrote the first controller, chose practice cases, inspected failures and edited the Python code between runs. Later it wrote a regression test for skills it had lost. That's what *heuristic learning* (HL) means here.

At the wheel there's just a Python function. It gets a 160 × 120 RGB frame every 100 ms and returns two wheel speeds. There were no model calls during a drive and no weight updates in this experiment.

| Change | Before | After | What counted |
| --- | ---: | ---: | --- |
| [01 · Change the pavement colour](data/01/transfer.csv) | 24/72 | 72/72 | Finish |
| [02 · Paint a bright stripe](data/02/pairs.csv) | 36/48 | 48/48 | Finish |
| [03 · Resurface part of the road and vary the edges](data/03/judge_pairs.csv) | 48/80 | 80/80 | Stay within the tighter limits |
| [04 · Try to recover lost routes](data/04/b02_pairs.csv) | 569/572 | 569/572 | Same limits, known routes |
| [05 · Replay past failures](data/05-06/regression.csv) | 569/572 | 572/572 | Same limits, known routes |
| [06 · Avoid one post](data/05-06/rows.csv) | 0/24 | 24/24 | Finish without contact |

Each row compares two versions on its own set. Those three recovered cases were one bend in three colours. The model had access to the old scores. On 24 fresh routes, raising and tilting the camera and narrowing its field of view dropped the number within the tighter limits from 24 to 11. All 24 still finished.

## Check the results

```sh
python3 check.py
```

Python 3.9+ is enough. This checks the tables, matches the historical runs by seed and first frame, and calculates when the rover touched the post on Z00 from the logged poses. [How the runs were scored](data/README.md)

To drive Z00 again, install Webots and use a Python environment with the packages below. I tested Webots R2027a and Python 3.9 on macOS. Set `WEBOTS_BIN` to the executable if yours is elsewhere.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export WEBOTS_BIN=/Applications/Webots.app/Contents/MacOS/webots
python run.py hl6 block Z00
python run.py hl6 double Z00
```

Omit the track ID to run a whole set. Every invocation writes to a new folder under `runs/`. A working graphics session is required. Different renderers can change the camera image.

[Download the run records, learning history and sample camera streams](https://github.com/Gelmezon/hl-driving/releases/tag/hl06). The recordings come from a simulated differential-drive rover on an 88 cm wide road. No physical vehicle or road traffic was involved.
