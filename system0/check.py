"""Check controller identities and compute the paired results from the road logs."""

import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROGRAMS = {f"{arm}{i}" for arm in "AB" for i in (1, 2, 3)}


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def check_files():
    records = read("selected.csv")
    assert len(records) == 30
    for record in records:
        path = ROOT / record["round"]
        for directory, field in [("drivers", "driver_sha256"), ("offline", "offline_sha256")]:
            if record[field]:
                src = path / directory / (record["program"] + ".py")
                assert hashlib.sha256(src.read_bytes()).hexdigest() == record[field], src
                ast.parse(src.read_text())
    for number in range(7, 12):
        folder = f"{number:02}"
        assert {r["program"] for r in records if r["round"] == folder} == PROGRAMS
        with gzip.open(ROOT / folder / "tracks.json.gz", "rt") as f:
            plan = json.load(f)
        if number == 11:
            assert len(plan["new"]) == len(plan["extra"]) == 36
            continue
        ids = {(suite, q["key"]) for suite, qs in plan.items() for q in qs}
        roads = read(folder + "/roads.csv")
        for k in PROGRAMS:
            runs = [r for r in roads if r["program"] == k]
            assert len(runs) == len(ids)
            assert {(r["suite"], r["track"]) for r in runs} == ids
        assert len({(r["track"], r["first"]) for r in roads}) == len(ids)


def finishes(number, suite, arm):
    roads = read(number + "/roads.csv")
    cases = [r for r in roads if r["program"][0] == arm and r["suite"] == suite]
    return sum(int(r["complete"]) for r in cases), len(cases)


def check_drives():
    for number, suite, expected in [
        ("07", "double", [(0, 24), (24, 24)]),
        ("07", "fresh", [(0, 72), (50, 72)]),
        ("08", "test", [(72, 72), (72, 72)]),
        ("09", "new", [(144, 144), (144, 144)]),
        ("10", "new", [(95, 108), (99, 108)]),
    ]:
        totals = [finishes(number, suite, arm) for arm in "AB"]
        assert totals == expected, (number, totals)
        print(number, suite, *[f"{a}/{b}" for a, b in totals])


def check_selection():
    selected = {r["program"]: r["version"] for r in read("11/summary.csv")}
    assert set(selected) == PROGRAMS
    for k, version in selected.items():
        record = next(r for r in read("selected.csv") if r["round"] == "11" and r["program"] == k)
        assert record["version"] == version
        last = next(r for r in read("11/iterations.csv") if r["program"] == k and r["version"] == "2")
        assert last["active"] == version

    def chosen(file):
        return [r for r in read(file) if r["version"] == selected[r["program"]]]

    old, new = chosen("11/history.csv"), chosen("11/new.csv")
    for arm in "AB":
        roads = [r for r in old if r["program"][0] == arm]
        assert len({(r["program"], r["id"]) for r in roads}) == len(roads) == 708
        passes = losses = 0
        for r in roads:
            ok = int(r["passed"])
            score = 100 * min(float(r["post"] or "inf"), float(r["edge"])) if ok else 0
            assert abs(score - float(r["cm"])) < 0.00001
            loss = score + 0.001 < float(r["start_cm"]) or ok < int(r["before"])
            assert int(loss) == int(r["loss"])
            passes += ok
            losses += loss
        assert (passes, losses) == {"A": (701, 1), "B": (698, 0)}[arm]
        print("11", arm, "old", passes, "passed,", losses, "lower scores")
        for test in ("hidden", "extra"):
            cases = [r for r in new if r["program"][0] == arm and r["test"] == test]
            assert len({(r["program"], r["id"]) for r in cases}) == len(cases) == 108
            start = sum(r["start"] == "pass" for r in cases)
            end = sum(r["outcome"] == "pass" for r in cases)
            lost = sum(r["start"] == "pass" and r["outcome"] != "pass" for r in cases)
            assert (start, end) == {"hidden": (106, 106), "extra": (70, 81)}[test]
            assert lost == int(arm == "A")
            print("11", arm, test, start, "to", end, "gained", end - start + lost, "lost", lost)

    faults = read("11/fault.csv")
    switches = [r for r in faults if r["entry"] != r["chosen"]]
    assert len(faults) == 72 and len(switches) == 25
    assert all(r["outcome"] == r["perturbed"] for r in switches)
    print("11 wheel bias: 25 switches, 0 increases in clearance")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check_files()
    check_drives()
    check_selection()
