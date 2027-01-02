from collections import deque
from math import cos, sin, tan
import numpy as np


class Driver:
    """Follow the outside pavement boundaries, independent of interior markings."""

    rows = [59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69]

    def __init__(self):
        f = 80 / tan(.84)
        s, c = sin(.23), cos(.23)
        self.rays = []
        for row in self.rows:
            h = .127 / (f*s + (row-59.5)*c)
            # Forward distance from the axle and lateral metres per pixel.
            self.rays.append((.112 + h*(f*c - (row-59.5)*s), h))
        self.near_rays = []
        for row in (89,93,97,101,105):
            h = .127 / (f*s + (row-59.5)*c)
            self.near_rays.append((row, .112+h*(f*c-(row-59.5)*s),h))
        self.lane_h=.127/(f*s+(np.arange(53,88,2)-59.5)*c)
        self.lane_x=.112+self.lane_h*(f*c-(np.arange(53,88,2)-59.5)*s)
        self.confirm=0
        self.side=0
        self.done=False
        self.candidate=None
        self.pose=None
        self.missing=0
        self.last_k=0.
        self.last_ds=0.
        self.travel=0.
        self.shift=0.
        self.trim=0.
        self.innovations=deque(maxlen=9)
        self.curvature = None
        self.ground = None
        self.half = .451
        self.width_history = deque(maxlen=60)

    @staticmethod
    def cylinder(rgb):
        # A vertical cylinder starts near the horizon. Both silhouettes
        # must persist down the image, ending at a plausible footprint.
        a=rgb[43:72].astype(np.int16)
        gradients=np.max(np.abs(np.diff(a[:8],axis=1)),axis=2)
        counts=(gradients>5).sum(axis=0)
        cuts=np.flatnonzero(counts>=5)+1
        best=None
        if len(cuts)>38:
            return None
        for i,l in enumerate(cuts):
            for r in cuts[i+1:]:
                w=r-l
                if w<7 or w>23 or abs((r+l)/2-80)>50:
                    continue
                block=a[:,l+1:r-1]
                if np.median(np.max(np.ptp(block[1:7],axis=0),axis=-1))>10:
                    continue
                v=np.max(np.abs(np.diff(block,axis=0)),axis=2)
                base=np.median(v,axis=1)
                lo,hi=max(3,round(.86*w)-2),min(len(base),round(1.01*w)+3)
                bottom=lo+int(np.argmax(base[lo:hi]))
                contrast=base[bottom]
                if contrast<5:
                    continue
                height=bottom+1
                if abs(height-.94*w)>max(2.4,.21*w):
                    continue
                if height>7 and np.median(base[1:height-2])>5:
                    continue
                score=float(counts[l-1]+counts[r-1])+min(contrast,50)/20+w*.13-.65*abs(height-.94*w)
                if best is None or score>best[0]:
                    best=score,(l+r)*.5-80,w,bottom+1
        if best is None:
            return None
        score,pixels,w,height=best
        f=80/tan(.84)
        bearing=pixels*cos(.23)/f
        by_width=.144*f*(1+bearing*bearing)**.5/(cos(.23)*w)
        by_height=9.6/height+.045
        x=.112+.62*by_width+.38*by_height
        y=(x-.112)*bearing
        return x,y

    def road_line(self,rgb,side):
        # Project scanline endpoints onto the ground; fit each straight
        # boundary y = d + m*x. Right in the image is positive here.
        img=rgb[53:88:2].astype(np.int16)
        jumps=np.max(np.abs(np.diff(img,axis=1)),axis=2)>6
        ok=np.any(jumps,axis=1)
        # A shoulder can hide the ground at the edge of the image.
        # Search for the painted boundary directly adjacent to grass.
        near_ground=np.max(np.abs(img-self.ground),axis=2)<12
        change=np.diff(img.mean(axis=2),axis=1)
        models=[]
        for sign in (-1,1):
            start=img[:,0 if sign<0 else -1]
            mask=ok & (np.max(np.abs(start-self.ground),axis=1)<14)
            cuts=(1+np.argmax(jumps,axis=1) if sign<0 else
                  159-np.argmax(jumps[:,::-1],axis=1))
            paint=((change>28)&near_ground[:,:-1] if sign<0 else
                   (change < -28)&near_ground[:,1:])
            valid=paint.any(axis=1)
            edge=(1+np.argmax(paint,axis=1) if sign<0 else
                  159-np.argmax(paint[:,::-1],axis=1))
            if valid.sum()>=4:
                mask=valid
                cuts=edge
            if np.sum(mask)<3:continue
            x=self.lane_x[mask]
            y=((cuts-80)*self.lane_h)[mask]
            for _ in range(2):
                dx=x-x.mean()
                m=float(dx@(y-y.mean()))/max(1e-6,float(dx@dx))
                b=float(np.median(y-m*x))
                good=np.abs(y-m*x-b)<.025
                if good.sum()<3:break
                x,y=x[good],y[good]
            if abs(m)<1.3 and len(x)>=3 and np.ptp(x)>.065:
                norm=(1+m*m)**.5
                d=b-sign*self.half*norm
                residual=float(np.median(np.abs(y-m*x-b)))
                if abs(d/norm)<.46 and residual<.021:
                    score=len(x)+min(6.,12.*float(np.ptp(x)))-180.*residual
                    if sign==side:
                        score+=8.
                    if side and self.pose is not None:
                        pd,pm=self.pose
                        delta=abs(d/norm-pd)+.32*abs(m-pm)
                        if delta>.19:
                            continue
                        score-=55.*delta
                    models.append((score,d,m))
        if not models:return None
        _,d,m=max(models)
        return d,m

    def step(self,rgb):
        left,right=self.follow(rgb)
        if self.done:
            return left,right
        if self.side==0:
            obj=self.cylinder(rgb)
            if obj is None:
                self.confirm=0
                self.candidate=None
                return left,right
            x,y=obj
            line=self.road_line(rgb,0)
            if line is None:
                self.confirm=0
                self.candidate=None
                return left,right
            d,m=line
            norm=(1+m*m)**.5
            offset=(y-d-m*x)/norm
            distance=(x+m*y)/norm
            if abs(offset)>.285 or distance<.40 or distance>1.85:
                self.confirm=0
                self.candidate=None
                return left,right
            if self.candidate is not None:
                old_x,old_y=self.candidate
                if abs(distance-old_x+.035)>.24 or abs(offset-old_y)>.09:
                    self.confirm=0
                else:
                    offset=.6*offset+.4*old_y
                    distance=.65*distance+.35*(old_x-.035)
            self.candidate=(distance,offset)
            self.confirm+=1
            if self.confirm<2:
                return left,right
            if abs(offset)<.014:
                self.side=-1 if d/norm+.22*m>0 else 1
            else:
                self.side=-1 if offset>0 else 1
            self.shift=self.side*(.252-.50*min(.18,abs(offset)))
            self.travel=distance
            self.pose=(d/norm,m)
            self.last_k=self.curvature or 0.
        else:
            pd,pm=self.pose
            ds=self.last_ds
            norm=(1+pm*pm)**.5
            self.travel-=ds/norm
            pd+=ds*pm/norm
            pm=max(-1.,min(1.,pm-ds*(self.last_k-self.trim)*(1+pm*pm)))
            self.pose=(pd,pm)
            line=self.road_line(rgb,self.side)
            if line is not None:
                d,m=line
                measured=d/(1+m*m)**.5
                gain=.78 if self.missing else .62
                if (not self.missing and ds>.02 and abs(m-pm)<.075 and
                        abs(measured-pd)<.035 and abs(self.last_k)<1.6):
                    innovation=gain*(m-pm)/(ds*(1+pm*pm))
                    self.innovations.append(max(-.85,min(.85,innovation)))
                    if len(self.innovations)>=5:
                        correction=float(np.median(self.innovations))
                        self.trim=max(-.48,min(.48,self.trim+.085*correction))
                else:
                    self.innovations.clear()
                self.pose=(pd+gain*(measured-pd),pm+gain*(m-pm))
                self.missing=0
            else:
                self.missing+=1
                self.innovations.clear()
        pd,pm=self.pose
        if self.travel<-.99 or (self.travel<-.58 and abs(pd)<.038 and abs(pm)<.10):
            self.done=True
            return left,right
        if self.travel>.25:
            amount=min(1.,max(0.,(1.48-self.travel)/.40))
            amount=max(amount,.55)
            goal=self.shift*amount
        elif self.travel>-.28:
            goal=self.shift
        else:
            t=min(1.,(-self.travel-.28)/.36)
            goal=self.shift*(1.-t*t*(3.-2.*t))
        k=18.5*(pd+goal)+6.5*pm+self.trim/1.09
        limit=2.65 if self.travel>.32 else 2.35
        k=max(-limit,min(limit,k))
        if self.missing>5:
            k=max(-1.5,min(1.5,k))
        self.curvature=k
        self.last_k=k*1.09
        speed=6.6 if abs(k)>1.55 else 7.35
        self.last_ds=.0045*speed
        turn=k*.084*1.09
        return speed*(1+turn),speed*(1-turn)

    def follow(self, rgb):
        widths, close_edges, far_edges = [], [], []
        recovery = []
        markings = []
        half = self.half
        band = rgb[self.rows].astype(np.int16)
        # The inside of a sharp bend can fill one upper corner with asphalt.
        # Track a common off-road colour across frames rather than averaging
        # incompatible colours from the two sides.
        outside = rgb[45:54, [0,1,2,-3,-2,-1]].reshape(-1,3).astype(np.int16)
        if self.ground is None:
            candidates = outside[::3]
            matches = np.max(np.abs(candidates[:,None]-outside),axis=2) <= 6
            # A bend can put pavement in one upper corner. Break colour
            # support ties using the surface directly ahead of the axle.
            support = matches.sum(axis=1)
            pavement = np.median(band[-3:,50:110], axis=(0,1))
            on_road = np.max(np.abs(candidates-pavement),axis=1) < 11
            confidence = support * np.where(on_road,.62,1.)
            self.ground = candidates[np.argmax(confidence)].astype(float)
        same = np.max(np.abs(outside-self.ground),axis=1) <= 9
        if same.any():
            self.ground += .15 * (outside[same].mean(axis=0)-self.ground)
        ground = np.rint(self.ground).astype(np.int16)
        jumps = np.max(np.abs(np.diff(band, axis=1)), axis=2) > 4
        # A gravel shoulder may separate the grass from the painted rim.
        # Look for a bright narrow ridge even when the image ends on gravel.
        light = band.mean(axis=2)
        match = np.max(np.abs(band[:,[0,-1]] - ground), axis=2) <= 10
        for row, (on_l,on_r), changes, (x, h), brightness, line in zip(
                self.rows, match, jumps, self.rays, light, band):
            cuts = np.flatnonzero(changes) + 1
            if not len(cuts):
                continue
            left = cuts[0] if on_l else 0
            right = cuts[-1] if on_r else 160
            internal_left = internal_right = False
            verified_left = verified_right = False
            ridge_threshold = .245 if on_l and on_r else .125
            for lo,hi in zip(cuts[:-1],cuts[1:]):
                if (hi-lo)*h > .115:
                    continue
                if brightness[(lo+hi)//2] < max(brightness[lo-1],brightness[hi])+28:
                    continue
                # Paint surrounded by the same pavement is not a shoulder.
                before, after = line[lo-1], line[hi]
                if np.max(np.abs(before-after)) <= 6:
                    internal_left |= lo == left
                    internal_right |= hi == right
                    if (hi-lo)*h <= .08:
                        markings.append((x, ((lo+hi)*.5-80)*h))
                    continue
                # A narrow exposed strip of light pavement between dark
                # materials is not a bright marking.
                peak = brightness[(lo+hi)//2]
                if np.count_nonzero(np.abs(brightness-peak)<4)>hi-lo+20:
                    continue
                # A thin patch of grass next to a rim remains informative
                # even if a gravel strip covers the side of the frame.
                grass_l = np.max(np.abs(before-ground)) <= 9
                grass_r = np.max(np.abs(after-ground)) <= 9
                if grass_l and not grass_r:
                    left = lo
                    verified_left = True
                elif grass_r and not grass_l:
                    right = hi
                    verified_right = True
                elif (80-lo)*h > ridge_threshold and (not left or (lo-left)*h > .145):
                    left = lo
                elif (hi-80)*h > ridge_threshold and (right==160 or (right-hi)*h > .145):
                    right = hi
            # In a span narrower than the road, prefer a confirmed
            # pavement-to-ground border over paint surrounded by pavement.
            if left and right < 160 and (right-left)*h < .83:
                if verified_left and internal_right and not verified_right:
                    right = 160
                if verified_right and internal_left and not verified_left:
                    left = 0
            # When the pavement and ground are similar in colour, the
            # two jumps may describe just one rim instead of two edges.
            if left and right < 160 and (right-left)*h < .72:
                if max(80-left,right-80)*h < .20:
                    continue
                choose_left = left+right < 160
                if len(cuts)==4 and (right-left)*h > .38:
                    lw,rw = cuts[1]-cuts[0],cuts[-1]-cuts[-2]
                    if max(lw,rw)*h > .07 and max(lw,rw)>1.65*min(lw,rw):
                        choose_left=lw>rw
                if choose_left:
                    right = 160
                else:
                    left = 0

            # A clipped stripe can leave a single jump on the opposite side.
            if left > 110 or right < 50:
                continue

            # Infer effective half-width by requiring both edges to yield
            # the same curvature. Use only roughly symmetric observations.
            if left > 0 and right < 160:
                mid = ((left+right)/2 - 80)*h
                span = (right-left)*h/2
                if abs(mid) < .07 and .41 < span < .50:
                    width = half
                    for _ in range(4):
                        k = 2*mid/(x*x + span*span + mid*mid - width*width)
                        width = span*(1-k*mid)
                    if .427 < width < .48:
                        widths.append(width)

            if row == 62:
                continue
            dest = close_edges if row >= 63 else far_edges
            # Each edge is a concentric circle with radius R +/- half.
            for cut, offset in ((left, -half), (right, half)):
                if 0 < cut < 160:
                    y = (cut-80)*h
                    denom = x*x + y*y - half*half
                    if denom <= .015:
                        continue
                    estimate = 2*(y-offset)/denom
                    # Reject interior paint, including when a rim is clipped.
                    if self.curvature is not None:
                        residual = y-offset-.5*self.curvature*denom
                        if abs(residual) > .125:
                            if row <= 61:
                                recovery.append(estimate)
                            continue
                    dest.append((row, estimate))

        if len(widths) >= 2:
            self.width_history.append(float(np.median(widths)))
            if len(self.width_history) >= 6:
                self.half = float(np.median(self.width_history))

        # Emphasise the closest visible part of the boundary. Use the
        # slope of the preview estimates to approximate a shorter lookahead.
        edges = close_edges if len(close_edges) >= 2 else far_edges + close_edges
        speed = 8.
        if edges:
            last = edges[-1][0]
            target = float(np.median([v for r,v in edges if r >= last-3]))
            if len(far_edges) >= 2 and last >= 65:
                distant = float(np.median([v for r,v in far_edges]))
                target += .6 * max(-.45,min(.45,target-distant))
        elif recovery:
            target = float(np.median(recovery))
        elif self.curvature is None or abs(self.curvature) > 2.:
            # A large initial heading error may put a single border in the
            # centre of the preview. Check where that line reaches the car.
            nearby = rgb[80:95:2].astype(np.int16)
            rows,cols = np.where(np.max(np.abs(np.diff(nearby,axis=1)),axis=2)>4)
            target = .9 * (self.curvature or 0.)
            if len(set(rows)) >= 4:
                position = np.median(cols) - 79.5
                if abs(position) > 15:
                    target = 3. if position < 0 else -3.
            speed = 5.5
        else:
            speed = 5.5
            target = .9 * (self.curvature or 0.)

        # Only follow a centre marking when the preview geometry agrees
        # across several rows. A single narrow bright band is insufficient.
        if edges and len(markings)>=5 and abs(target)<2.:
            errors = [abs(y-.5*target*(x*x+y*y)) for x,y in markings]
            if np.median(errors) < .021:
                near=[]
                for row,x,h in self.near_rays:
                    line=rgb[row].astype(np.int16)
                    cuts=np.flatnonzero(np.max(np.abs(np.diff(line,axis=0)),axis=1)>18)+1
                    if len(cuts)!=2:
                        continue
                    lo,hi=cuts
                    if (hi-lo)*h>.08 or np.max(np.abs(line[lo-1]-line[hi]))>8:
                        continue
                    if line[(lo+hi)//2].mean() < line[lo-1].mean()+30:
                        continue
                    y=((lo+hi)*.5-80)*h
                    near.append(2*y/(x*x+y*y))
                if len(near)>=3:
                    delta=float(np.median(near))-target
                    target += .8*max(-.55,min(.55,delta))

        if self.curvature is None or abs(self.curvature) > 2.:
            # With a severe initial heading error a border can cross the
            # image centre. Resolve the side using its extension near the car.
            extended = rgb[82:93:2].astype(np.int16)
            nr,nc = np.where(np.max(np.abs(np.diff(extended,axis=1)),axis=2)>12)
            ar,ac = np.where(jumps[5:])
            if len(set(nr))>=5 and len(set(ar))>=5:
                here = np.median(nc)-79.5
                ahead = np.median(ac)-79.5
                if (abs(ahead)<20 and abs(here)>20 and
                        abs(here-ahead)>24 and np.ptp(ac)<55 and np.ptp(nc)<65):
                    target = -3. if here>0 else 3.

        # Limit sudden changes, allowing a faster unwind after a bend.
        if self.curvature is not None:
            rate = .50 if abs(target) < abs(self.curvature) else .30
            target = min(self.curvature+rate, max(self.curvature-rate, target))
        self.curvature = min(3., max(-3., target))
        turn = min(.30, max(-.30, self.curvature * .084 * 1.09))
        return speed*(1+turn), speed*(1-turn)
