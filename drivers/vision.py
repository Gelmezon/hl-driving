from math import sin, cos, tan
import numpy as np


class Driver:
    """Pursue the projected center of visible asphalt."""
    def __init__(self):
        f = 80 / tan(.84)
        s, c = sin(.23), cos(.23)
        self.rays = []
        for row in range(58,64):
            h = .127 / (f*s + (row-59.5)*c)
            self.rays.append((row, .112+h*(f*c-(row-59.5)*s), h))
        self.curvature = 0.

    def step(self, rgb):
        estimates = []
        for row, x, h in self.rays:
            road = np.flatnonzero(rgb[row,:,2] > rgb[row,:,1])
            if len(road):
                y = (.5*(road[0]+road[-1])-79.5)*h
                estimates.append(2*y / (x*x+y*y))
        if estimates:
            self.curvature = sum(estimates)/len(estimates)
        turn = self.curvature * .084
        v = 8.
        return v*(1+turn), v*(1-turn)
