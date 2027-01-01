from collections import deque
from math import cos, sin, tan
import numpy as np


class Driver:
    """Follow the two outer road edges with a bounded correction from near markings."""

    rows = [59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 89, 93, 97, 101, 105]

    def __init__(self):
        f = 80 / tan(.84)
        s, c = sin(.23), cos(.23)
        self.rays = []
        for row in self.rows:
            h = .127 / (f*s + (row-59.5)*c)
            # Forward distance from the axle and lateral metres per pixel.
            self.rays.append((.112 + h*(f*c - (row-59.5)*s), h))
        self.curvature = None
        self.half = .426
        self.width_history = deque(maxlen=60)

    @staticmethod
    def markings(line, cuts, h):
        # Distinguish paint over pavement from paint bordering the ground.
        internal = set()
        for lo, hi in zip(cuts[1:-2], cuts[2:-1]):
            if (hi-lo)*h > .08:
                continue
            if (np.max(np.abs(line[lo-1] - line[hi])) < 12 and
                    line[(lo+hi)//2].mean() > line[lo-1].mean() + 35):
                internal.update((lo, hi))
        return internal

    def step(self, rgb):
        widths, near, close_edges, far_edges = [], [], [], []
        half = self.half
        band = rgb[self.rows].astype(np.int16)
        jumps = np.max(np.abs(np.diff(band, axis=1)), axis=2) > 20
        for row, line, changes, (x, h) in zip(self.rows, band, jumps, self.rays):
            cuts = [0, *(np.flatnonzero(changes) + 1), 160]
            internal = self.markings(line, cuts, h)
            if row >= 89:
                if len(internal) == 2:
                    y = (sum(internal)/2 - 80)*h
                    near.append(2*y/(x*x + y*y))
                continue

            cuts = [cut for cut in cuts if cut not in internal]
            i = int(np.argmax(np.diff(cuts)))
            left, right = cuts[i], cuts[i+1]

            # Infer effective half-width by requiring both edges to yield
            # the same curvature. Use only roughly symmetric observations.
            if left > 0 and right < 160:
                mid = ((left+right)/2 - 80)*h
                span = (right-left)*h/2
                if abs(mid) < .07 and .38 < span < .47:
                    width = half
                    for _ in range(4):
                        k = 2*mid/(x*x + span*span + mid*mid - width*width)
                        width = span*(1-k*mid)
                    if .39 < width < .45:
                        widths.append(width)

            if row < 62:
                continue
            dest = close_edges if row >= 66 else far_edges
            # Each edge is a concentric circle with radius R +/- half.
            for cut, offset in ((left, -half), (right, half)):
                if 0 < cut < 160:
                    y = (cut-80)*h
                    denom = x*x + y*y - half*half
                    if denom > .015:
                        dest.append(2*(y-offset)/denom)

        if len(widths) >= 2:
            self.width_history.append(float(np.median(widths)))
            if len(self.width_history) >= 6:
                self.half = float(np.median(self.width_history))

        edges = close_edges if len(close_edges) >= 2 else far_edges + close_edges
        speed = 8.
        if edges:
            target = float(np.median(edges))
            if len(near) >= 3:
                delta = float(np.median(near)) - target
                target += .8 * max(-.55, min(.55, delta))
        elif len(near) >= 3:
            target = float(np.median(near))
        else:
            speed = 5.5
            target = .9 * (self.curvature or 0.)

        # Limit sudden changes, allowing a faster unwind after a bend.
        if self.curvature is not None:
            rate = .50 if abs(target) < abs(self.curvature) else .30
            target = min(self.curvature+rate, max(self.curvature-rate, target))
        self.curvature = min(3., max(-3., target))
        turn = min(.30, max(-.30, self.curvature * .084 * 1.09))
        return speed*(1+turn), speed*(1-turn)
