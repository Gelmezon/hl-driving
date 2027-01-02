import hashlib
import json
import math
import os
import select
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from controller import Supervisor

base = Path(__file__).resolve().parents[2]
cfg = json.loads((base / "job.json").read_text())
goal = base / "data" / cfg["name"]
s = Supervisor()


def step(n=1):
    if s.step(20 * n) == -1:
        raise RuntimeError("Webots halted")


def posts(q):
    if "layout" in q:
        return q["layout"]
    return [q[k] for k in ("obstacle", "second") if q.get(k)]


def render(q):
    prev = s.getFromDef("ROAD")
    if prev:
        prev.remove()
        step()
    pts = q["points"]

    def ribbon(low, high, z, color, start=-1.2, end=10.5):
        coords = []
        for x, y, a in pts:
            for width in (low, high):
                coords.append(
                    f"{x - width * math.sin(a):.6f} {y + width * math.cos(a):.6f} {z:.4f}"
                )
        ix = " ".join(
            f"{i} {i + 2} {i + 3} {i + 1} -1"
            for i in range(0, len(coords) - 2, 2)
            if start <= (i // 2 - 23.5) * 0.05 < end
            and not (z == 0.003 and q.get("dash") and (i // 2) % 20 >= 11)
        )
        return (
            "Shape { appearance PBRAppearance { baseColor "
            + color
            + " metalness 0 roughness 1 } geometry IndexedFaceSet { coord Coordinate { point [ "
            + " ".join(coords)
            + " ] } coordIndex [ "
            + ix
            + " ] } }"
        )

    w = q["width"] / 2
    marking = ""
    if q.get("mark", 0) > 0:
        offset = q.get("offset", 0.0)
        marking = ribbon(
            offset - q["mark"] * 0.5,
            offset + q["mark"] * 0.5,
            0.003,
            q.get("paint", ".75 .75 .75"),
        )
    for n, (a, b, l, h, c) in enumerate(q.get("tiles", [])):
        marking += ribbon(l, h, 0.003 + n * 0.0001, c, a, b)
    node = (
        "DEF ROAD Group { children [ "
        + ribbon(-w, w, 0.001, q["asphalt"])
        + marking
        + ribbon(-w, -w + q.get("rim", 0.033), 0.002, q.get("edge", ".94 .93 .88"))
        + ribbon(w - q.get("rim", 0.033), w, 0.002, q.get("edge", ".94 .93 .88"))
        + " ] }"
    )
    for bx, by in posts(q):
        node = node[:-3] + (
            " Transform {{ translation {:.6f} {:.6f} 0.065 children [ Shape {{ appearance PBRAppearance {{ baseColor {} metalness 0 }} geometry Cylinder {{ radius 0.072 height 0.13 }} }} ] }} ] }}".format(
                bx, by, q.get("color", "0.83 0.25 0.04")
            )
        )
    s.getRoot().getField("children").importMFNodeFromString(-1, node)
    s.getFromDef("GROUND").getField("baseColor").setSFColor(
        [float(x) for x in q["ground"].split()]
    )
    s.getFromDef("SUN").getField("intensity").setSFFloat(q["sun"])
    step(2)
    if s.getFromDef("ROAD") is None:
        raise RuntimeError("Missing track")


class Check:
    def __init__(self, q):
        self.p = np.asarray(q["points"])[:, :2]
        self.v = np.diff(self.p, axis=0) / 0.05
        self.half = q["width"] / 2
        self.f = np.array(
            [
                [0.0, 0.0],
                [0.1035, 0.098],
                [0.1035, -0.098],
                [-0.1035, -0.098],
                [-0.1035, 0.098],
            ]
        )

    def __call__(self, x, y, a):
        co = math.cos(a)
        sn = math.sin(a)
        pts = self.f @ np.array([[co, sn], [-sn, co]]) + [x, y]
        dx = pts[:, 0, None] - self.p[:-1, 0]
        dy = pts[:, 1, None] - self.p[:-1, 1]
        along = np.clip(dx * self.v[:, 0] + dy * self.v[:, 1], 0, 0.05)
        err = (dx - along * self.v[:, 0]) ** 2 + (dy - along * self.v[:, 1]) ** 2
        ix = np.argmin(err, axis=1)
        e = np.sqrt(err[np.arange(5), ix])
        return (ix[0] - 24) * 0.05 + along[0, ix[0]], e[0], self.half - max(e[1:])


def go():
    car = s.getSelf()
    tr = car.getField("translation")
    rot = car.getField("rotation")
    cam = s.getDevice("front")
    motors = [s.getDevice(x) for x in ("left", "right")]

    def drive(l, r):
        motors[0].setVelocity(float(l))
        motors[1].setVelocity(float(r))

    def pose():
        a = car.getOrientation()
        return [*car.getPosition()[:2], math.atan2(a[3], a[0])]

    def send(tag, n):
        proc.stdin.write(tag)
        proc.stdin.flush()
        if not select.select([proc.stdout], [], [], 8)[0]:
            raise RuntimeError("policy took >8s")
        data = proc.stdout.read(n)
        if len(data) != n:
            raise ValueError("driver failed, see log")
        return data

    step(2)
    car.saveState("rest")
    plan = json.loads((base / "plan.json").read_text())
    with (goal / "scores.jsonl").open("w") as log:
        for group, index in cfg["cases"]:
            q = plan["sets"][group][index]
            judge = Check(q)
            name = q["key"]
            folder = goal / name
            folder.mkdir()
            render(q)
            cam.disable()
            car.loadState("rest")
            car.resetPhysics()
            step()
            for m in motors:
                m.setPosition(float("inf"))
                m.setVelocity(0.0)
            x, y, a = q["init"]
            tr.setSFVec3f([x, y, 0.058])
            rot.setSFRotation([0.0, 0.0, 1.0, a])
            car.resetPhysics()
            cam.enable(100)
            step(15)
            if send(b"R", 1) != b"K":
                raise RuntimeError("Driver reset failed")
            trace = []
            actions = []
            progress = 0
            status = "timeout"
            bias = False
            costs = []
            best = 0
            for i in range(360):
                img = (
                    np.frombuffer(cam.getImage(), np.uint8)
                    .reshape(120, 160, 4)[:, :, :3]
                    .copy()
                )
                if i == 0:
                    first = hashlib.sha256(img).hexdigest()
                if i < 6 or (i % 10 == 0):
                    cv2.imwrite(
                        str(folder / f"{i:03d}.png"),
                        img,
                        [cv2.IMWRITE_PNG_COMPRESSION, 1],
                    )
                l, r, dt = struct.unpack(
                    "ddd", send(b"I" + img[:, :, ::-1].tobytes(), 24)
                )
                if not math.isfinite(l + r) or max(abs(l), abs(r)) > 11.000001:
                    raise ValueError("invalid motor command")
                bias = bias or progress >= q["bias_start"]
                act = l * (1 + q["bias"]) if bias else l
                drive(act, r)
                costs.append(dt * 1000)
                actions.append([i, l, r, act, dt * 1000])
                for j in range(5):
                    step()
                    x, y, a = pose()
                    progress, cte, margin = judge(x, y, a)
                    best = max(best, progress)
                    trace.append([i * 5 + j + 1, x, y, a, progress, cte, margin])
                    for bx, by in posts(q):
                        dx, dy = bx - x, by - y
                        u, v = (
                            abs(dx * math.cos(a) + dy * math.sin(a)),
                            abs(dy * math.cos(a) - dx * math.sin(a)),
                        )
                        if math.hypot(max(0, u - 0.1035), max(0, v - 0.098)) <= 0.072:
                            status = "contact"
                            break
                    if status == "contact":
                        break
                    if margin < 0:
                        status = "outside"
                        break
                    if progress >= 8:
                        status = "pass"
                        break
                if status != "timeout":
                    break
            drive(0.0, 0.0)
            np.savetxt(
                folder / "trajectory.csv",
                np.asarray(trace),
                delimiter=",",
                header="step,x,y,theta,s,abs_lateral,margin",
                comments="",
                fmt="%.9f",
            )
            np.savetxt(
                folder / "actions.csv",
                np.asarray(actions),
                delimiter=",",
                header="frame,left,right,actual_left,compute_ms",
                comments="",
                fmt="%.8f",
            )
            row = {
                "track": name,
                "status": status,
                "progress": round(float(progress), 5),
                "best": round(float(best), 5),
                "seconds": len(trace) * 0.02,
                "frames": len(actions),
                "first": first,
                "p95_ms": round(float(np.percentile(costs, 95)), 4),
            }
            print(json.dumps(row), file=log, flush=True)
            print(name, status, round(progress, 2), flush=True)
    (goal / "done").write_text("ok")


proc = subprocess.Popen(
    [sys.executable, "-I", "-B", str(base / "execute.py"), str(goal / "driver.py")],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=(goal / "driver.log").open("w"),
    cwd=str(goal),
    env={
        k: v
        for k, v in os.environ.items()
        if k in ["PATH", "LANG", "LC_ALL", "HOME", "TMPDIR"]
    },
)
exit_code = 1
try:
    go()
    exit_code = 0
finally:
    proc.terminate()
    s.simulationQuit(exit_code)
