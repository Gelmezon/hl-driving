"""Fresh process for one run. stdin contains RGB frames only."""

import importlib.util
import struct
import sys
import time

import numpy as np


def main():
    out = sys.stdout.buffer
    sys.stdout = sys.stderr
    path = sys.argv[1]
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    driver = None
    while True:
        mode = sys.stdin.buffer.read(1)
        if mode == b"R":
            driver = module.Driver()
            out.write(b"K")
            out.flush()
        elif mode == b"I":
            raw = sys.stdin.buffer.read(57600)
            a = np.frombuffer(raw, dtype=np.uint8).reshape(120, 160, 3).copy()
            t = time.perf_counter()
            l, r = driver.step(a)
            dt = time.perf_counter() - t
            out.write(struct.pack("ddd", float(l), float(r), dt))
            out.flush()
        else:
            break


if __name__ == "__main__":
    main()
