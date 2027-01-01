"""Feed recorded RGB frames to HL06 and compare both wheel speeds with HL05."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

from drivers.hl6 import Driver

FRAME = np.dtype([("rgb", "u1", (120, 160, 3)), ("wheels", "<f8", (2,))])


def replay(path, record):
    frames = np.frombuffer(zlib.decompress(path.read_bytes()), dtype=FRAME)
    label = record["track"]
    if (
        len(frames) != record["frames"]
        or hashlib.sha256(frames[0]["rgb"][:, :, ::-1].tobytes()).hexdigest()
        != record["first"]
    ):
        raise ValueError(f"Recording does not match {label}")
    driver = Driver()
    for index, frame in enumerate(frames):
        command = driver.step(frame["rgb"].copy())
        if not np.array_equal(command, frame["wheels"]):
            raise ValueError(f"{label} first difference at frame {index}")
    return len(frames)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, help="Unpacked N13 folder or full HL-Lab directory"
    )
    root = p.parse_args().root
    seen = set()
    total = 0
    for index in sorted(root.glob("capture/*/data/hl5/scores.jsonl")):
        records = index.read_text().splitlines()
        for stream in sorted(index.parent.glob("episode*.z")):
            row = json.loads(records[int(stream.stem[7:])])
            total += replay(stream, row)
            seen.add(row["track"])
    if not {"N13A", "N13B", "N13C"} <= seen:
        raise SystemExit("Expected all three N13 streams. Check the input folder.")
    print(f"{len(seen)} episodes, {total} matching command pairs")


if __name__ == "__main__":
    main()
