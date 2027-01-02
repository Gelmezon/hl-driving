"""Run one recorded road layout or a complete group in a new Webots project."""

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from sim.judge import assess

ROOT = Path(__file__).resolve().parent
SIM = ROOT / "sim"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drivers = {f.stem: f for f in (ROOT / "drivers").glob("*.py")}
    for f in (ROOT / "system0").glob("[0-9][0-9]/drivers/*.py"):
        drivers[f"{f.parent.parent.name}-{f.stem}"] = f
    p.add_argument("driver", choices=sorted(drivers))
    p.add_argument("suite", help="e.g. block, double, curves, new, extra")
    p.add_argument("track", nargs="?", help="e.g. Z00. Omit to run the whole suite.")
    p.add_argument("--port", type=int, default=1432)
    args = p.parse_args()
    app = Path(
        os.environ.get(
            "WEBOTS_APP", Path.home() / "Applications/RoverLab-R2027a/Webots.app"
        )
    )
    webots = os.environ.get("WEBOTS_BIN") or str(app / "Contents/MacOS/webots")
    world = args.suite if args.suite in ("narrow", "camera") else "stock"
    plan = "stock" if world != "stock" else args.suite
    source = SIM / "plans" / (plan + ".json")
    driver = drivers[args.driver]
    if driver.parent == ROOT / "drivers":
        if args.suite not in ("stock", "narrow", "camera", "stress", "block", "novel", "double"):
            p.error("Unknown original suite")
        sets = json.loads(source.read_text())["sets"]
    else:
        with gzip.open(driver.parent.parent / "tracks.json.gz", "rt") as f:
            sets = json.load(f)
        if args.suite not in sets:
            p.error("Choose a suite from " + ", ".join(sets))
        sets = {args.suite: sets[args.suite]}

    cases = [
        (k, i)
        for k, v in sets.items()
        for i, q in enumerate(v)
        if not args.track or q["key"] == args.track
    ]
    if not cases:
        p.error("Unknown track. Try " + next(iter(sets.values()))[0]["key"])
    if not shutil.which(webots):
        p.error("Set WEBOTS_BIN to your Webots executable.")
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    base = Path(tempfile.mkdtemp(dir=out, prefix=f"{args.driver}-{args.suite}-"))
    bench = base / "controllers/bench"
    data = base / "data" / args.driver
    for d in (bench, data, base / "worlds"):
        d.mkdir(parents=True)
    shutil.copyfile(SIM / "worlds" / (world + ".wbt"), base / "worlds/road.wbt")
    shutil.copyfile(SIM / "bench.py", bench / "bench.py")
    shutil.copyfile(SIM / "execute.py", base / "execute.py")
    (base / "plan.json").write_text(json.dumps({"sets": sets}))
    shutil.copyfile(driver, data / "driver.py")
    (bench / "runtime.ini").write_text(f"[python]\nCOMMAND={sys.executable}\n")
    (base / "job.json").write_text(json.dumps({"name": args.driver, "cases": cases}))
    print("Recording to", data, flush=True)
    with (base / "webots.log").open("w") as log:
        proc = subprocess.run(
            [
                webots,
                "--minimize",
                f"--port={args.port}",
                "--batch",
                "--mode=fast",
                "--no-rendering",
                "--stdout",
                "--stderr",
                str(base / "worlds/road.wbt"),
            ],
            check=False,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=120 + 60 * len(cases),
        )
    if proc.returncode or not (data / "done").exists():
        raise SystemExit(f"Webots did not finish. See {base / 'webots.log'}")
    rows = [
        json.loads(line) for line in (data / "scores.jsonl").read_text().splitlines()
    ]
    if [r["track"] for r in rows] != [sets[g][i]["key"] for g, i in cases]:
        raise SystemExit("Incomplete or out-of-order results")
    for row, (g, i), (_, ok, robust, _, _) in zip(rows, cases, assess(data)):
        label = row["status"]
        if ok and not any(sets[g][i].get(k) for k in ("obstacle", "layout")):
            label = "robust" if robust else "pass"
        print(row["track"], label, f"{row['progress']:.5f} m")


if __name__ == "__main__":
    main()
