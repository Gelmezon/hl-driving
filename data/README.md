# Reading a run

For Z00, [block.csv](Z00/block.csv) and [double.csv](Z00/double.csv) contain the original 20 ms pose samples. The road goes along the x axis. Coordinates are metres, positive y is left, and heading is in radians. `s` is progress measured along the road. `margin` measures clearance between the road edge and the closest corner of the rover.

The rectangle is 0.207 m long and 0.196 m wide. A post has a radius of 0.072 m. Rotate its centre into the car's coordinates, take the distance to the rectangle and subtract the radius. When the gap reaches zero, the simulation stops. On Z00 the front of the rover touches the second post while the axle is still roughly 17 cm short of its centre. No impact dynamics are modelled.

## Scoring

A finish requires 8 m in at most 36 seconds with all four corners on the road throughout and no post contact. For the stricter **robust** grade, take the samples at or beyond 0.75 m. The 95th percentile of absolute lateral error must be at most 10 cm, and the minimum corner clearance at least 16 cm. The percentile uses the nearest rank. The figure for a run that ends before 0.75 m is missing. In the obstacle tests, steering away from the centre is intentional, so use the finish and contact columns.

| Round | Where to look | How to read it |
| --- | --- | --- |
| 01 | [transfer](01/transfer.csv) | Filter for `novel`. The old driver is the final first-stage controller. The revised driver is [iter.py](../drivers/iter.py). |
| 02 | [pairs](02/pairs.csv) | Combine `target` and `fresh` for 48 stripe tests. The 204 retained cases are in the `retained` subtotal of [summary](02/summary.csv). Subtotals overlap. |
| 03 | [judge_pairs](03/judge_pairs.csv) | `past` has 348 prior tests. `extra` has 144 new markings and `counter` has 80 surface and edge tests. Pass and robust differ. |
| 04 | [R05](04/r05_summary.csv) and [B02](04/b02_summary.csv) | Each compares a candidate to HL03. On the 572 historical cases R05 finished 544 and scored robust on 524. B02 scored robust on 569. [hl4.py](../drivers/hl4.py) is B02. |
| 05–06 | [rows](05-06/rows.csv) and [scores](05-06/scores.csv) | One row per run, then counts by engine, model and group. The unique run key is `engine, model, track`. `policy` is the SHA-256 of the driver. `first` hashes the first BGR frame, before conversion to RGB. |

In [regression.csv](05-06/regression.csv), `before` is the **best historical grade**. For the immediately preceding version, join [B02 runs](04/b02_runs.csv) to the `capture/past*` rows by track, checking layout seed and first frame. There are 572 matches from 124 seeds. The remaining 366 rechecks cover 362 development configurations and four repeats. On 13 of those 366 drives a shoulder mesh folded on a tight bend. The remaining 353 met the tighter limits. [Mesh checks](05-06/coverage.csv)

## Where the 2,350 runs came from

| Engine | Runs | Purpose |
| --- | ---: | --- |
| lab, obslab | 300 | Development, including unsuccessful attempts |
| train | 192 | Six batches of return-based search over three steering parameters |
| capture/past*, capture/seen* | 938 | HL05 regression drives |
| stock, narrow, camera | 648 | Nine drivers on the same 24 new routes with three setups |
| stress | 144 | Three versions, 24 routes, two initial heading offsets |
| block, novel, double | 128 | Standard posts, new appearances, paint controls and the second-post test |

The setups share a conservative footprint. Wheel spacing dropped from 16.8 to 14.6 cm and body mass rose from 0.33 to 0.51 kg. The camera variant also raised the camera 2.6 cm, increased pitch from 0.23 to 0.30 rad and reduced horizontal field of view from 1.68 to 1.53 rad. Compare the [world files](../sim/worlds).

The fixed visual controller was written for comparison. The initial, vision and iter drivers are earlier checkpoints. Training budgets differ. Repeated routes and archived development results make these counts unsuitable for estimating independent trials or claiming one learning method is generally better.

## Rechecking the release

Download the [five release files](https://github.com/Gelmezon/hl-driving/releases/tag/hl06) into an empty folder. From the repository root, with `D` set to that folder, run the checks you need.

```sh
D="$PWD/runs/downloads"
(cd "$D" && shasum -a 256 -c "$OLDPWD/data/SHA256SUMS")
tar -xf "$D/trials.tar.xz" -C "$D"
unzip -q "$D/posts.zip" -d "$D"
python3 check.py --trials "$D/trials" --posts "$D/posts"

unzip -q "$D/history.zip" -d "$D"
python3 -B "$D/history/pupil/memory/course_C.py"

unzip -q "$D/N13.zip" -d "$D"
python3 replay.py "$D/N13"
```

The trials archive includes batch scores, road plans and code snapshots from all six rounds. The check above verifies the 2,350 late-stage rows against original scores and controller hashes. The posts archive contains trajectories, initial images and wheel logs from 72 HL05 and HL06 runs. The history archive has 3,741 records in 67 batches. Running the learner's selection code should find three lost grades and 61 warnings, then reproduce the 15-case shortlist.

The [shadow log](05-06/shadow_hl6.csv) covers 938 recorded episodes. HL06 gave the same commands as HL05 on all 207,932 recorded frames. This was offline replay, excluded from the 2,350 runs. The public RGB sample includes N13A, N13B and N13C, 669 frames in total. The other frame streams and the full compressed per-step history are omitted. Only replay needs NumPy among these checks.
