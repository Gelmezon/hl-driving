from collections import deque
from math import cos, sin, tan, atan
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
        self.candidate=None
        self.pending=None
        self.pending_count=0
        self.next_post=None
        self.pose=None
        self.prev_angle=None
        self.prev_k=0.
        self.bias_k=0.
        self.lost=0
        self.range_updates=0
        self.line_half=None
        self.line_widths=deque(maxlen=18)
        self.curvature = None
        self.ground = None
        self.half = .451
        self.width_history = deque(maxlen=60)

    @staticmethod
    def cylinder(rgb):
        # A vertical cylinder starts near the horizon. Both silhouettes
        # must persist down the image, ending at a plausible footprint.
        a=rgb[43:76].astype(np.int16)
        gradients=np.max(np.abs(np.diff(a[:8],axis=1)),axis=2)
        counts=(gradients>5).sum(axis=0)
        cuts=np.flatnonzero(counts>=5)+1
        best=None
        if len(cuts)>38:
            return None
        for i,l in enumerate(cuts):
            for r in cuts[i+1:]:
                w=r-l
                if w<7 or w>26 or abs((r+l)/2-80)>49:
                    continue
                block=a[:,l+1:r-1]
                if np.median(np.max(np.ptp(block[1:7],axis=0),axis=-1))>10:
                    continue
                v=np.max(np.abs(np.diff(block,axis=0)),axis=2)
                base=np.median(v,axis=1)
                lo,hi=max(5,round(.88*w)-2),min(len(base),round(1.04*w)+4)
                bottom=lo+int(np.argmax(base[lo:hi]))
                contrast=base[bottom]
                if contrast<5 or bottom<.70*w or bottom>1.25*w+2:
                    continue
                score=float(counts[l-1]+counts[r-1])+min(contrast,50)/20+w*.17
                if best is None or score>best[0]:
                    best=score,(l+r)*.5-80,w,bottom+1
        if best is None:
            return None
        score,pixels,w,height=best
        bearing=pixels*.01358
        z_width=10.6*(1+bearing*bearing)**.5/w
        z_base=9.6/height+.036
        x=.112+.62*z_width+.38*z_base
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
                d=b-sign*.45*norm
                residual=float(np.median(np.abs(y-m*x-b)))
                if abs(d)<.5 and residual<.021:
                    models.append((len(x)+(15 if sign==side else 0),sign,b,m,len(x),residual))
        if not models:return None
        if len(models)==2:
            _,_,bl,ml,nl,rl=models[0]
            _,_,br,mr,nr,rr=models[1]
            if abs(ml-mr)<.085 and min(nl,nr)>=4:
                m=(ml*nl+mr*nr)/(nl+nr)
                norm=(1+m*m)**.5
                half=(br-bl)/(2*norm)
                if .422<half<.505 and max(rl,rr)<.014:
                    self.line_widths.append(half)
                    self.line_half=float(np.median(self.line_widths))
                    return .5*(bl+br),m
        _,sign,b,m,_,_=max(models)
        half=self.line_half if self.line_half is not None else self.half
        half=max(.43,min(.495,half))
        return b-sign*half*(1+m*m)**.5,m

    def step(self,rgb):
        left,right=self.follow(rgb)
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
                return left,right
            d,m=line
            norm=(1+m*m)**.5
            offset=(y-d-m*x)/norm
            dist=(x+m*y)/norm
            if abs(offset)>.27 or dist<.39 or dist>1.85:
                self.confirm=0
                return left,right
            if self.candidate is not None and self.confirm:
                old_dist,old_offset=self.candidate
                if abs(dist-old_dist+.036)>.26 or abs(offset-old_offset)>.078:
                    self.confirm=0
                else:
                    offset=.55*offset+.45*old_offset
                    dist=.55*dist+.45*(old_dist-.036)
            self.candidate=(dist,offset)
            self.confirm+=1
            if self.confirm<2:
                return left,right
            self.side=-1 if offset>0 else 1
            self.shift=self.side*(.241-.42*min(.17,abs(offset)))
            self.travel=dist
            self.range_updates=0
            self.pending=None
            self.pending_count=0
            self.next_post=None
            self.pose=(d/norm,atan(m))
            self.prev_angle=None
            self.prev_k=0.
            self.lost=0
        ds=.0045*7.*(1.+.084*max(-.65,min(.65,self.bias_k)))
        line=self.road_line(rgb,self.side)
        e,a=self.pose
        if self.prev_angle is not None:
            a-=ds*(self.prev_k+self.bias_k)
            e+=ds*sin(.5*(a+self.prev_angle))
            advance=ds*cos(.5*(a+self.prev_angle))
            self.travel-=advance
            if self.pending is not None:
                pd,po=self.pending
                self.pending=(pd-advance,po)
            if self.next_post is not None:
                nd,no=self.next_post
                self.next_post=(nd-advance,no)
        accepted=False
        if line is not None:
            d,m=line
            measured_e=d/(1+m*m)**.5
            measured_a=atan(m)
            if abs(measured_e-e)<.075+.012*min(self.lost,5) and abs(measured_a-a)<.15+.02*min(self.lost,5):
                if self.prev_angle is not None and not self.lost:
                    residual=(self.prev_angle-measured_a)/ds-self.prev_k
                    self.bias_k=.92*self.bias_k+.08*max(-.85,min(.85,residual))
                e=.75*measured_e+.25*e
                a=.75*measured_a+.25*a
                accepted=True
        self.lost=0 if accepted else self.lost+1
        self.pose=(e,a)
        # Refine range as the silhouette grows, with a bounded innovation.
        obj=None
        if self.lost<=3 and self.travel<1.8:
            obj=self.cylinder(rgb)
            if obj is not None and .48<self.travel<1.55:
                ox,oy=obj
                along=ox*cos(a)+oy*sin(a)
                lateral=oy*cos(a)-ox*sin(a)-e
                innovation=along-self.travel
                if abs(innovation)<.155 and abs(lateral)<.235 and .53<along<1.58:
                    gain=.20 if self.range_updates<5 else .12
                    self.travel+=gain*max(-.085,min(.085,innovation))
                    self.range_updates+=1
        # Observe subsequent posts even while passing the active one.
        if self.travel<.78 and self.lost<=3:
            observed=False
            if obj is not None:
                x,y=obj
                dist=x*cos(a)+y*sin(a)
                offset=y*cos(a)-x*sin(a)-e
                if (.38<dist<1.85 and abs(offset)<.26 and
                        dist-self.travel>.46):
                    observed=True
                    if self.pending is not None:
                        pd,po=self.pending
                        if abs(pd-dist)<.19 and abs(po-offset)<.075:
                            dist=.55*dist+.45*pd
                            offset=.48*offset+.52*po
                            self.pending_count+=1
                        else:
                            self.pending_count=1
                    else:
                        self.pending_count=1
                    self.pending=(dist,offset)
                    if self.pending_count>=2:
                        if self.next_post is None:
                            self.next_post=(dist,offset)
                        else:
                            nd,no=self.next_post
                            if abs(nd-dist)<.22 and abs(no-offset)<.095:
                                self.next_post=(.65*nd+.35*dist,.70*no+.30*offset)
                            elif dist<nd-.25 and self.pending_count>=3:
                                self.next_post=(dist,offset)
            if not observed:
                self.pending=None
                self.pending_count=0
        switch_distance=.235
        if self.next_post is not None:
            nd,no=self.next_post
            if self.range_updates>=3 and nd<.98 and self.side*no>.075:
                switch_distance=.195
        if self.next_post is not None and self.travel < -switch_distance:
            nd,no=self.next_post
            if nd>.16:
                # A short gap makes crossing the centreline expensive.
                # Retain the current side when there is room to pass there.
                short=max(0.,min(1.,(1.16-nd)/.46))
                keep_limit=.034+.038*short
                if self.side*no>keep_limit:
                    self.side=-self.side
                toward=self.side*no
                if toward>0.:
                    clearance=min(.286,.238+.86*toward)
                else:
                    clearance=.241-.42*min(.17,-toward)
                self.shift=self.side*clearance
                self.travel=nd
                self.range_updates=0
            self.next_post=None
            self.pending=None
            self.pending_count=0
        if self.travel<-.91 or (self.travel<-.53 and abs(e)<.045 and abs(a)<.10):
            self.side=0
            self.confirm=0
            self.candidate=None
            self.prev_angle=None
            self.line_widths.clear()
            self.line_half=None
            self.curvature=max(-1.5,min(1.5,12*e+5*a-self.bias_k))
            turn=self.curvature*.084
            return 7.*(1+turn),7.*(1-turn)
        goal=self.shift if self.travel>-.31 else 0.
        error=e+goal
        urgent=(self.travel>0 and self.travel<1.12 and abs(error)>.18)
        if urgent:
            k=26.*error+7.8*a-self.bias_k
        else:
            k=21.*error+7.*a-self.bias_k
        limit=3.25 if urgent else 2.85
        self.prev_k=max(-limit,min(limit,k))
        self.prev_angle=a
        self.curvature=self.prev_k
        turn=self.prev_k*.084
        return 7.*(1+turn),7.*(1-turn)

    def near_boundary(self,rgb,ground):
        # Identify the exterior by its connected run from the image margin.
        # The near field is too narrow to see both borders when centred.
        rows=np.arange(79,104,2)
        img=rgb[rows].astype(np.int16)
        outside=np.max(np.abs(img-ground),axis=2)<=9
        jump=np.max(np.abs(np.diff(img,axis=1)),axis=2)>5
        f=80/tan(.84)
        h=.127/(f*sin(.23)+(rows-59.5)*cos(.23))
        x=.112+h*(f*cos(.23)-(rows-59.5)*sin(.23))
        best=None
        for sign in (-1,1):
            mask=outside if sign<0 else outside[:,::-1]
            changes=jump if sign<0 else jump[:,::-1]
            n=np.argmax(~mask,axis=1)
            valid=(n>=5)&(n<=119)&(~mask[:,-1])
            indices=np.arange(len(rows))
            valid &= changes[indices,np.maximum(0,n-1)]
            # A real edge must lead to a sustained non-ground surface.
            for j in (3,8,15,23):
                valid &= ~mask[indices,np.minimum(159,n+j)]
            if valid.sum()<5:
                continue
            xx=x[valid]
            yy=((80-n)*h)[valid]
            dx=xx-xx.mean()
            slope=float(dx@(yy-yy.mean()))/max(1.e-7,float(dx@dx))
            intercept=float(np.median(yy-slope*xx))
            good=np.abs(yy-intercept-slope*xx)<.016
            if good.sum()<5 or np.ptp(xx[good])<.035 or abs(slope)>1.25:
                continue
            # Positive slope means the vehicle is already moving away.
            gap=intercept+.34*slope
            if gap>.205 or (slope>.22 and gap>.115):
                continue
            strength=max(0.,min(3.,2.*(.30-gap)/(.34**2)-1.3*max(0.,slope)))
            if best is None or strength>best[0]:
                best=(strength,-sign*strength)
        return None if best is None else best[1]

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
        # A coherent close border can override stale preview curvature.
        if self.side==0:
            guard=self.near_boundary(rgb,ground)
            if guard is not None and abs(guard)>.85:
                if guard>0:
                    target=max(target,guard)
                else:
                    target=min(target,guard)
                if abs(guard)>1.65:
                    speed=min(speed,6.2)
        self.curvature = min(3., max(-3., target))
        turn = min(.30, max(-.30, self.curvature * .084 * 1.09))
        return speed*(1+turn), speed*(1-turn)
