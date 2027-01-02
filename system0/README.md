# What happened at the second post?

[HK_Sir (@wings_kin)](https://x.com/wings_kin/status/2139103985294581972) suggested adding a System 0 step to classify the task. I went back to the eight roads where the rover had hit the second post. I had the model revise the same driver three times independently per arm. The ordinary HL drivers hit the second post on all 24 attempts. With the extra step, all 24 finished.

On eight more roads with the posts 1.48 m apart, the second group finished just twice in 24 attempts. At 2.38 m on the same layouts it finished all 24. [Watch the comparison](https://github.com/Gelmezon/hl-driving/releases/download/hl11/HL07-Webots.mp4) · [中文实验笔记](README.zh.md)

## How the comparison works

A gets the driving task, the starting controller and feedback from practice runs. B gets the same inputs plus a short note from another model call. That call sees the task alone and lists its goal, completion criteria and uncertainties. See the [actual prompt](07/prompts/intent.txt) and [first response](07/prompts/classification-1.txt). The model edits Python between runs. Only the camera controller runs on the rover.

A1 and B1 start with identical code, as do the other two pairs. All six start from the round 6 driver in round 7. From round 8 on, each pair starts from the previous round's B driver with the same number. These comparisons measure adding a fresh interpretation at that stage. Prior B edits carry over to both arms. There are three pairs, and B gets an extra call. This cannot isolate the effect of classification from the extra inference.

| Round | Routes scored | A · ordinary HL | B · System 0 + HL |
| --- | --- | ---: | ---: |
| [07](07/report.md) | Eight original two-post roads | 0/24 | 24/24 |
| [07](07/roads.csv) | Fresh two-post layouts | 0/72 | 50/72 |
| [08](08/report.md) | Shorter gaps | 72/72 | 72/72 |
| [09](09/report.md) | Clearance tests, finishes only | 144/144 | 144/144 |
| [10](10/report.md) | Posts on bends | 95/108 | 99/108 |
| [11](11/report.md) | Three posts, starting score 106/108 | 106/108 | 106/108 |
| [11](11/new.csv) | Harder follow-up, starting score 70/108 | 81/108 | 81/108 |

Each count pools the three drivers running the same routes within a round. The harder follow-up was added after seeing the high starting score. A gained 12 cases and lost one. B gained 11 and lost none. Keeping the smaller of edge and post clearance unchanged can still hide a drop in one distance. The [two-distance check](11/safety.csv) found three such regressions against the starting drivers in A and one in B, counting all drops in either distance on previously successful roads.

## Reproduce a result

From the repository root, run `python3 system0/check.py` with Python 3.9 or later. It checks the selected drivers against their recorded hashes, recomputes the totals above and checks the wheel-bias test. For closed-loop runs use the [Webots setup](../README.md#check-the-results).

```sh
python run.py 07-A1 double double_Z00
python run.py 07-B1 double double_Z00
python run.py 11-B3 curves C34
python run.py 11-B3-v2 curves C34
python run.py 11-B3 new T27
python run.py 11-B3-v2 new T27
```

On C34, the version selector [rejected B3's second edit](11/offline/B3.py). It had only 2.75 cm to the road edge, down from 6.42 cm at the start. On T27 that rejected edit was the only one of the three versions to finish. T27 was hidden until the decision had been made. [Video at 00:37 and 01:02](https://github.com/Gelmezon/hl-driving/releases/download/hl11/HL11-Webots.mp4)

Each round contains the selected `drivers/`, the task and classifications in `prompts/`, road layouts and scores. In rounds 10 and 11 the separate `offline/` functions process test history. [selected.csv](selected.csv) maps each driver to its actual version. In round 11 a suffix such as `-v2` identifies an unselected edit. See [all decisions](11/iterations.csv), [individual old roads](11/history.csv) and [wheel-bias retests](11/fault.csv). Distances are metres unless a column says cm or mm. A failed run scores zero. A change of at most 0.01 mm is treated as numerical noise.

The [release](https://github.com/Gelmezon/hl-driving/releases/tag/hl11) contains videos and experiment records. The longer Chinese reports describe files in the original round archives. The full round 5 RGB recordings needed for optional frame-by-frame replay are not included.
