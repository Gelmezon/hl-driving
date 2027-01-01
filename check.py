"""Check the published tables and reconstruct the Z00 contact from the logged poses."""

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


if __name__ == "__main__":
    rows = read("05-06/rows.csv")
    archive(rows)
    learning(rows)
    obstacles(rows)
