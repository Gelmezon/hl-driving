from math import sin, cos, tan
import numpy as np


class Driver:
    """Estimate the turn from either offset curve of the road."""
    rows = slice(62, 67)

    def __init__(self):
        f = 80 / tan(.84)
        s, c = sin(.23), cos(.23)
        self.rays = []
        for row in range(self.rows.start, self.rows.stop):
            h = .127 / (f*s + (row-59.5)*c)
            self.rays.append((.112+h*(f*c-(row-59.5)*s), h))
        self.curvature = None

    def step(self, rgb):
        estimates = []
        half = .426
        # A road stripe forms a sharp transition on either side of the
        # broad, gently shaded road surface. Use contrast, not hue.
        band = rgb[self.rows].astype(np.int16)
        jumps = np.max(np.abs(np.diff(band, axis=1)), axis=2) > 20
        for line, changes, (x, h) in zip(band, jumps, self.rays):
            cuts = [0, *(np.flatnonzero(changes) + 1), 160]
            # A narrow stripe between two pieces of the same surface
            # is a candidate center marking, unlike a painted outer edge.
            internal = set()
            for lo, hi in zip(cuts[1:-2], cuts[2:-1]):
                if (hi - lo)*h > .08:
                    continue
                if np.max(np.abs(line[lo-1] - line[hi])) < 12 and (
                        line[(lo + hi)//2].mean() > line[lo-1].mean() + 35):
                    internal.update((lo, hi))
            cuts = [cut for cut in cuts if cut not in internal]
            i = int(np.argmax(np.diff(cuts)))
            left, right = cuts[i], cuts[i + 1]
            # Measure the edge between pixels. Skip any clipped side.
            # Edge is a circle concentric with the path, radius R +/- half.
            if left > 0:
                y = (left - 80)*h
                estimates.append(2*(y+half)/(x*x+y*y-half*half))
            if right < 160:
                y = (right - 80)*h
                estimates.append(2*(y-half)/(x*x+y*y-half*half))
        if estimates:
            target = float(np.median(estimates))
            if self.curvature is not None:
                # Suppress sudden pitch-induced jumps while following steady bends.
                target = min(self.curvature+.30, max(self.curvature-.30, target))
            self.curvature = min(3., max(-3., target))
        if self.curvature is None:
            return 8., 8.
        turn = min(.30,max(-.30, self.curvature * .084 * 1.09))
        v = 8.
        return v*(1+turn), v*(1-turn)
