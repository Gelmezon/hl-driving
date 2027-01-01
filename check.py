"""Check the published tables and reconstruct the Z00 contact from the logged poses."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / "data" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def report(label, results, expected):
    check(tuple(results) == expected, f"{label}: got {results}, expected {expected}")
    print(f"{label:34}", "  ".join(str(v) for v in results))


def archive(rows):
    versions = defaultdict(list)
    for row in rows:
        versions[row["engine"], row["model"], row["group"]].append(row)
    check(
        len(rows) == len({(r["engine"], r["model"], r["track"]) for r in rows}) == 2350,
        "missing or duplicate episode",
    )
    for score in read("05-06/scores.csv"):
        key = score["engine"], score["model"], score["group"]
        trials = versions.pop(key)
        counts = Counter(r["status"] for r in trials)
        totals = [
            len(trials),
            counts["pass"],
            sum(int(r["robust"]) for r in trials),
            counts["contact"],
            counts["outside"],
            counts["timeout"],
        ]
        check(
            totals
            == [
                int(score[k])
                for k in ("n", "finished", "robust", "contact", "outside", "timeout")
            ],
            key,
        )
    check(not versions, "incomplete score table")
    hashes = {
        p.stem: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "drivers").glob("*.py")
    }
    for r in rows:
        if r["engine"] not in ("lab", "obslab", "train"):
            check(hashes[r["model"]] == r["policy"], r["model"])
        check((r["passed"] == "1") == (r["status"] == "pass"), r["track"])
    print(f"{len(rows)} scored Webots runs in HL05 and HL06")


def learning(rows):
    paint = read("01/transfer.csv")
    report(
        "HL01   colours, finish /72",
        [
            sum(
                r["status"] == "pass"
                for r in paint
                if r["version"] == v and r["set"] == "novel"
            )
            for v in ("old", "revised")
        ],
        (24, 72),
    )
    stripes = [r for r in read("02/pairs.csv") if r["group"] in ("target", "fresh")]
    check(len(stripes) == 48, "stripe sets")
    report(
        "HL02   stripes, finish /48",
        [sum(r[v] == "pass" for r in stripes) for v in ("old", "new")],
        (36, 48),
    )
    pairs = read("03/judge_pairs.csv")
    for area, n, expected in (("counter", 80, (48, 80)), ("past", 348, (348, 345))):
        items = [r for r in pairs if r["area"] == area]
        check(len(items) == n, area)
        report(
            f"HL03   {area}, robust /{n}",
            [sum(int(r[v + "_robust"]) for r in items) for v in ("old", "new")],
            expected,
        )
    past = {r["track"]: r for r in rows if r["engine"].startswith("capture/past")}
    check(
        len(past) == 572 and len({r["seed"] for r in past.values()}) == 124,
        "past layouts",
    )
    before = {r["track"]: r for r in read("04/b02_runs.csv") if r["track"] in past}
    check(before.keys() == past.keys(), "HL04 and HL05 track IDs differ")
    for k, r in past.items():
        check(
            (before[k]["layout"], before[k]["first_frame"]) == (r["seed"], r["first"]),
            k,
        )
    report(
        "HL04–5 history, robust /572",
        [sum(int(r["robust"]) for r in table.values()) for table in (before, past)],
        (569, 572),
    )
    print(
        "Recovered:", ", ".join(sorted(k for k in past if before[k]["robust"] == "0"))
    )
    replay = read("05-06/shadow_hl6.csv")
    check(
        {(x["folder"], x["key"]) for x in replay}
        == {
            (x["engine"].split("/")[1], x["track"])
            for x in rows
            if x["engine"].startswith("capture/")
        },
        "replay index",
    )
    check(
        len(replay) == 938
        and all(x["first_change"] == "-1" and x["identical"] == "1" for x in replay),
        "replay mismatch",
    )
    report(
        "HL06   frames in replay log",
        [sum(int(r["frames"]) for r in replay)],
        (207932,),
    )


def obstacles(rows):
    for suite, count in [("stock", 24), ("narrow", 24), ("camera", 11)]:
        runs = [r for r in rows if r["engine"] == suite and r["model"] == "hl6"]
        check(len(runs) == 24, suite)
        report(
            "HL06   " + suite + ", finish & robust /24",
            [sum(int(r[k]) for r in runs) for k in ("passed", "robust")],
            (24, count),
        )
    for model in ("hl5", "hl6"):
        posts = [
            r
            for r in rows
            if r["model"] == model
            and (
                r["engine"] == "block"
                or (r["engine"] == "novel" and r["group"] == "post")
            )
        ]
        check(len(posts) == 24, model)
        report(
            model.replace("hl", "HL0") + "   one post, finish /24",
            [sum(int(r["passed"]) for r in posts)],
            (24 if model == "hl6" else 0,),
        )
    single = {
        r["track"]: r for r in rows if r["engine"] == "block" and r["model"] == "hl6"
    }
    double = [r for r in rows if r["engine"] == "double"]
    check(
        len(double) == 8
        and all(
            single[r["track"]]["seed"] == r["seed"] and r["status"] == "contact"
            for r in double
        ),
        "paired test",
    )
    report("HL06   two posts, finish /8", [sum(int(r["passed"]) for r in double)], (0,))
    first_cases = {}
    for suite in ("block", "double"):
        cases = json.loads((ROOT / "sim/plans" / f"{suite}.json").read_text())["sets"][
            "block"
        ]
        if suite == "block":
            first_cases = {c["key"]: c for c in cases}
        else:
            for c in cases:
                original = {k: v for k, v in c.items() if k != "second"}
                check("second" in c and original == first_cases[c["key"]], c["key"])
        case = next(c for c in cases if c["key"] == "Z00")
        trace = read(f"Z00/{suite}.csv")
        for post in ("obstacle", "second"):
            if post not in case:
                continue
            hits = [i for i, t in enumerate(trace) if gap(t, *case[post]) <= 0]
            check(hits == ([len(trace) - 1] if post == "second" else []), f"Z00 {post}")
        distance = float(trace[-1]["s"])
        result = next(
            r
            for r in rows
            if r["engine"] == suite and r["track"] == "Z00" and r["model"] == "hl6"
        )
        check(round(distance, 5) == float(result["progress"]), suite)
        print(f"Z00    {suite:6} {result['status']:8} {distance:.5f} m")


def gap(row, bx, by):
    dx, dy = bx - float(row["x"]), by - float(row["y"])
    angle = float(row["theta"])
    c, s = math.cos(angle), math.sin(angle)
    u, v = abs(dx * c + dy * s), abs(dy * c - dx * s)
    return math.hypot(max(0, u - 0.1035), max(0, v - 0.098)) - 0.072


def source_records(root, rows):
    expected = {(r["engine"], r["model"], r["track"]): r for r in rows}
    for f in (root / "05-06").rglob("scores.jsonl"):
        engine = f.parents[2].relative_to(root / "05-06").as_posix()
        policy = hashlib.sha256((f.parent / "driver.py").read_bytes()).hexdigest()
        for line in f.read_text().splitlines():
            score = json.loads(line)
            key = (engine, f.parent.name, score["track"])
            r = expected.pop(key)
            check(
                policy == r["policy"]
                and r["status"] == score["status"]
                and r["first"] == score["first"]
                and float(r["progress"]) == score["progress"],
                key,
            )
    check(not expected, "missing source records")
    print(f"{len(rows)} source records agree with rows.csv")


def post_records(root, rows):
    commands = {}
    trials = [
        r
        for r in rows
        if r["engine"] in ("novel", "block", "double") and r["model"] in ("hl5", "hl6")
    ]
    check(len(trials) == 72, "missing obstacle results")
    for r in trials:
        engine, model, track = r["engine"], r["model"], r["track"]
        folder = root / engine / "data" / model / track
        sets = json.loads((root / engine / "plan.json").read_text())["sets"]
        case = next(c for group in sets.values() for c in group if c["key"] == track)
        with (folder / "trajectory.csv").open() as f:
            trace = list(csv.DictReader(f))
        check(round(float(trace[-1]["s"]), 5) == float(r["progress"]), folder)
        check(all(float(t["margin"]) >= 0 for t in trace), folder)
        if r["group"] == "paint":
            with (folder / "actions.csv").open() as f:
                commands[track, model] = [
                    (a["left"], a["right"]) for a in csv.DictReader(f)
                ]
            continue
        posts = [case[k] for k in ("obstacle", "second") if k in case]
        minimum = min(gap(t, *p) for p in posts for t in trace)
        check(abs(minimum - float(r["post_gap_m"])) <= 1e-7, folder)
        hits = [
            (i, j)
            for i, t in enumerate(trace)
            for j, p in enumerate(posts)
            if gap(t, *p) <= 0
        ]
        expected = (
            [(len(trace) - 1, len(posts) - 1)] if r["status"] == "contact" else []
        )
        check(hits == expected, folder)
    check(
        len(commands) == 16
        and all(commands[k, "hl5"] == commands[k, "hl6"] for k, _ in commands),
        "paint control commands",
    )
    print("72 obstacle and paint runs checked against poses and wheel logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, help="Unpacked trials directory")
    parser.add_argument("--posts", type=Path, help="Unpacked posts directory")
    args = parser.parse_args()

    rows = read("05-06/rows.csv")
    archive(rows)
    learning(rows)
    obstacles(rows)
    if args.trials:
        source_records(args.trials, rows)
    if args.posts:
        post_records(args.posts, rows)
