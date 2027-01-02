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
        self.lane_rows=np.arange(53,112,2)
        self.lane_h=.127/(f*s+(self.lane_rows-59.5)*c)
        self.lane_x=.112+self.lane_h*(f*c-(self.lane_rows-59.5)*s)
        self.candidate=None
        self.last_speed=0.
        self.last_line=None
        self.lost=0
        self.bias_est=0.
        self.prev_m=None
        self.prev_k=0.
        self.confirm=0
        self.side=0
        self.done=False
        self.pending=None
        self.urgent=False
        self.curvature = None
        self.ground = None
        self.half = .451
        self.width_history = deque(maxlen=60)
        self.bend_history=deque(maxlen=7)
        self.bend_mode=False
        self.bend_candidate=None
        self.bend_count=0
        self.bend_post=None
        self.bend_next=None
        self.bend_k=0.
        self.bend_offset=0.
        self.bend_edges={}
        self.bend_miss=0
        self.bend_side=0
        self.bend_shift=0.
        self.bend_fast=False
        self.bend_votes=0
        self.bend_switched=False
        self.bend_age=0.
        self.bend_passed=False
        self.bend_exit=0.
        self.bend_confidence=0.
        self.bend_seen=0
        self.bend_rows=np.arange(51,114)
        self.bend_h=.127/(f*s+(self.bend_rows-59.5)*c)
        self.bend_x=.112+self.bend_h*(f*c-(self.bend_rows-59.5)*s)

    @staticmethod
    def cylinder(rgb,wide=False):
        # A vertical cylinder starts near the horizon. Both silhouettes
        # must persist down the image, ending at a plausible footprint.
        a=rgb[43:83 if wide else 73].astype(np.int16)
        gradients=np.max(np.abs(np.diff(a[:8],axis=1)),axis=2)
        counts=(gradients>7).sum(axis=0)
        cuts=np.flatnonzero(counts>=5)+1
        best=None
        if len(cuts)>38:
            return None
        for i,l in enumerate(cuts):
            for r in cuts[i+1:]:
                w=r-l
                if w<7 or w>(34 if wide else 24) or abs((r+l)/2-80)>(62 if wide else 49):
                    continue
                block=a[:,l+1:r-1]
                if np.median(np.max(np.ptp(block[1:7],axis=0),axis=-1))>10:
                    continue
                v=np.max(np.abs(np.diff(block,axis=0)),axis=2)
                base=np.median(v,axis=1)
                lo,hi=max(5,round(.88*w)-2),min(len(base),round(1.01*w)+3)
                bottom=lo+int(np.argmax(base[lo:hi]))
                contrast=base[bottom]
                if contrast<6:
                    continue
                score=float(counts[l-1]+counts[r-1])+min(contrast,50)/20+w*.17
                if best is None or score>best[0]:
                    best=score,(l+r)*.5-80,w,bottom+1
        if best is None:
            return None
        score,pixels,w,height=best
        if wide:
            slope=pixels*.01358
            z1=10.6*(1.+slope*slope)**.5/w
            z2=9.6/height+.038
            z=.46*z1+.54*z2
            return float(.112+z),float(z*slope*max(.96,1.-.0048/(z*z)))
        x=.112+.5*(10.6/w+9.6/height)
        y=(x-.112)*pixels*.01358
        return x,y

    def road_line(self,rgb,side):
        # Project scanline endpoints onto the ground; fit each straight
        # boundary y = d + m*x. Right in the image is positive here.
        img=rgb[self.lane_rows].astype(np.int16)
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
            if len(x)>=5:
                ii,jj=np.triu_indices(len(x),1)
                span=x[ii]-x[jj]
                use=span>.075
                if np.any(use):
                    slopes=(y[ii[use]]-y[jj[use]])/span[use]
                    initial=float(np.median(slopes))
                    intercept=float(np.median(y-initial*x))
                    good=np.abs(y-initial*x-intercept)<.035
                    if good.sum()>=4:
                        x,y=x[good],y[good]
            for _ in range(2):
                dx=x-x.mean()
                m=float(dx@(y-y.mean()))/max(1e-6,float(dx@dx))
                b=float(np.median(y-m*x))
                good=np.abs(y-m*x-b)<.025
                if good.sum()<3:break
                x,y=x[good],y[good]
            if abs(m)<1.3 and len(x)>=3 and np.ptp(x)>.065:
                d=b-sign*self.half*(1+m*m)**.5
                if abs(d)<.5:
                    quality=len(x)+min(8.,12.*float(np.ptp(x)))
                    if sign==side:
                        quality+=12.
                    if side and self.last_line is not None:
                        pd,pm=self.last_line
                        quality-=min(25.,65.*abs(d-pd)+12.*abs(m-pm))
                    models.append((quality,d,m))
        if not models:return None
        _,d,m=max(models)
        return d,m

    def bend_boundaries(self,rgb):
        h=self.bend_h
        xx=self.bend_x
        a=rgb[self.bend_rows].astype(np.int16)
        ground=np.max(np.abs(a-self.ground),axis=2)<14
        jump=np.max(np.abs(np.diff(a,axis=1)),axis=2)>6
        delta=np.diff(a.mean(axis=2),axis=1)
        edges={}
        for sign in (-1,1):
            if sign<0:
                paint=(delta>25)&ground[:,:-1]
                border=jump&ground[:,:-1]&(~ground[:,1:])
                valid=ground[:,0]&border.any(axis=1)
                cuts=1+np.argmax(border,axis=1)
                pc=1+np.argmax(paint,axis=1)
            else:
                paint=(delta< -25)&ground[:,1:]
                border=jump&ground[:,1:]&(~ground[:,:-1])
                valid=ground[:,-1]&border.any(axis=1)
                cuts=159-np.argmax(border[:,::-1],axis=1)
                pc=159-np.argmax(paint[:,::-1],axis=1)
            painted=paint.any(axis=1)
            if painted.sum()>=4:
                cuts=np.where(painted,pc,cuts)
                valid=valid|painted
            x=xx[valid]
            y=((cuts-80)*h)[valid]
            if len(x)<3:
                continue
            keep=np.zeros(len(x),dtype=bool)
            dx=np.abs(np.diff(x))
            dy=np.abs(np.diff(y))
            good=(dy<.023+1.65*dx)&(dx<.19)
            keep[1:]|=good
            keep[:-1]|=good
            if keep.sum()>=3:
                edges[sign]=(x[keep],y[keep])
        self.bend_edges=edges

    @staticmethod
    def bend_move(obj,ds,k):
        x,y=obj[:2]
        a=ds*k
        ca,sa=cos(a),sin(a)
        u=x-ds*(1.-a*a/6.)
        v=y-.5*ds*a
        return (float(ca*u+sa*v),float(ca*v-sa*u))

    def bend_position(self,obj,base):
        x,y=obj
        estimates=[]
        for sign,(ex,ey) in self.bend_edges.items():
            dx=np.diff(ex)
            dy=np.diff(ey)
            length=dx*dx+dy*dy
            valid=(length>.000001)&(length<.045)&(np.abs(dy)<.025+1.7*np.abs(dx))
            if not valid.any():
                continue
            raw=((x-ex[:-1])*dx+(y-ey[:-1])*dy)/np.maximum(length,1.e-8)
            t=np.clip(raw,0.,1.)
            xx=ex[:-1]+t*dx
            yy=ey[:-1]+t*dy
            dist=(xx-x)**2+(yy-y)**2
            dist[~valid]=10.
            j=int(np.argmin(dist))
            gap=float(dist[j])**.5
            if gap>.65 or gap<.14 or abs(float(xx[j])-x)>.48:
                continue
            endpoint=(j==0 and raw[j]<0.) or (j==len(dx)-1 and raw[j]>1.)
            if j>0 and raw[j]<0. and not valid[j-1]:
                endpoint=True
            if j+1<len(dx) and raw[j]>1. and not valid[j+1]:
                endpoint=True
            quality=max(.18,1.-max(0.,gap-.40)*3.2)
            if endpoint:
                quality*=.28 if gap>.42 else .58
            if gap<.36:
                quality*=1.35
            estimates.append((quality,sign*(self.half-gap),gap,sign))
        guess=max(-.19,min(.19,y-.5*base*(x*x+y*y)))
        self.bend_confidence=0.
        if estimates:
            total=sum(e[0] for e in estimates)
            value=sum(e[0]*e[1] for e in estimates)/total
            if len(estimates)==2:
                mismatch=abs(estimates[0][1]-estimates[1][1])
                if mismatch<.085:
                    weight=.94
                    self.bend_confidence=1.
                else:
                    nearest=min(estimates,key=lambda e:e[2])
                    if nearest[2]<.385 and nearest[0]>.45:
                        value=nearest[1]
                        weight=.88
                        self.bend_confidence=.78
                    else:
                        weight=.56
                        self.bend_confidence=.38
            else:
                quality,value,gap,sign=estimates[0]
                weight=min(.90,.86*quality)
                if gap<.37:
                    weight=max(weight,.82)
                self.bend_confidence=min(.88,quality)
            guess=weight*value+(1.-weight)*guess
        return max(-.20,min(.20,float(guess)))

    def bend_magnitude(self,offset):
        a=self.bend_side*offset
        return max(.12,min(.272,.259+.78*a))

    def bend_accept(self,obj,offset):
        old_side=self.bend_side
        if not old_side:
            side=-1 if offset>0 else 1
        else:
            threshold=.027+.032*max(0.,min(1.,(1.12-obj[0])/.40))
            side=-old_side if old_side*offset>threshold else old_side
        self.bend_fast=bool(old_side and side!=old_side and obj[0]<1.09)
        self.bend_side=side
        self.bend_offset=offset
        self.bend_shift=side*self.bend_magnitude(offset)
        self.bend_post=obj
        self.bend_next=None
        self.bend_candidate=None
        self.bend_count=0
        self.bend_miss=0
        self.bend_votes=0
        self.bend_switched=False
        self.bend_age=0.
        self.bend_passed=False
        self.bend_exit=0.
        self.bend_seen=0
        self.bend_mode=True

    def bend_detect(self,obj,ds,k,base):
        if obj is None:
            self.bend_candidate=None
            self.bend_count=0
            return None
        x,y=obj
        if x<.43 or x>1.65 or abs(y)>.82:
            self.bend_candidate=None
            self.bend_count=0
            return None
        if self.bend_candidate is not None:
            px,py=self.bend_move(self.bend_candidate,ds,k)
            if abs(px-x)<.22 and abs(py-y)<.105:
                self.bend_count+=1
                x=.57*x+.43*px
                y=.57*y+.43*py
            else:
                self.bend_count=1
        else:
            self.bend_count=1
        self.bend_candidate=(x,y)
        if self.bend_count>=2 and x<=1.15:
            offset=self.bend_position((x,y),base)
            return (x,y,offset)
        return None

    def bend_preview(self,goal,base):
        models=[]
        guard=[]
        side=self.bend_side
        for sign,(x,y) in self.bend_edges.items():
            dist=sign*self.half-goal
            denom=x*x+y*y-dist*dist
            valid=(x>.285)&(x<.72)&(denom>.056)
            if valid.sum()>=3:
                xx=x[valid]
                yy=y[valid]
                den=denom[valid]
                kk=2.*(yy-dist)/den
                target=.405 if sign==side else .505
                order=np.argsort(np.abs(xx-target))[:9]
                values=kk[order]
                middle=float(np.median(values))
                spread=float(np.median(np.abs(values-middle)))
                if abs(middle)<7. and spread<1.4:
                    quality=(2.8 if sign==side else 1.)/(1.+2.5*spread+4.*abs(float(np.median(xx[order]))-target))
                    models.append((quality,middle))
            if sign==side:
                near=(x>.255)&(x<.485)&(sign*y>-.045)
                if near.sum()>=3:
                    xx=x[near]
                    yy=sign*y[near]
                    clearance=.171
                    bound=2.*(yy-clearance)/np.maximum(.052,xx*xx+yy*yy-clearance**2)
                    idx=np.argsort(np.abs(xx-.335))[:11]
                    guard.append(float(np.median(bound[idx])))
        if models:
            self.bend_miss=0
            q=sum(w for w,v in models)
            target=sum(w*v for w,v in models)/q
        else:
            self.bend_miss+=1
            target=.62*self.bend_k+.38*base if self.bend_miss<4 else base
        return target,min(guard) if guard else 4.3

    def bend_drive(self,rgb,ds,base,initial=False):
        side=self.bend_side
        if not initial:
            self.bend_boundaries(rgb)
            self.bend_age+=ds
            self.bend_post=self.bend_move(self.bend_post,ds,self.bend_k)
            if self.bend_next is not None:
                nx,ny,no=self.bend_next
                nx,ny=self.bend_move((nx,ny),ds,self.bend_k)
                self.bend_next=(nx,ny,no) if nx>.24 else None
            x,y=self.bend_post
            obj=self.cylinder(rgb,True)
            matched=False
            if obj is not None and x>.345 and abs(obj[0]-x)<.20 and abs(obj[1]-y)<.115:
                matched=True
                self.bend_seen+=1
                w=.48 if x>.58 else .34
                x+=w*(obj[0]-x)
                y+=w*(obj[1]-y)
                self.bend_post=(x,y)
                if x>.57:
                    offset=self.bend_position((x,y),base)
                    confidence=self.bend_confidence
                    if abs(offset-self.bend_offset)<.14 or confidence>.73:
                        w=.34 if confidence>.65 else .19
                        self.bend_offset=(1.-w)*self.bend_offset+w*offset
                        self.bend_shift=side*self.bend_magnitude(self.bend_offset)
                    if x>.76 and not self.bend_switched and self.bend_age<.37:
                        if side*offset>.061 and confidence>.55:
                            self.bend_votes+=1
                        else:
                            self.bend_votes=max(0,self.bend_votes-1)
                        if self.bend_votes>=2 and side*self.bend_offset>.025:
                            self.bend_side=-side
                            side=self.bend_side
                            self.bend_offset=offset
                            self.bend_shift=side*self.bend_magnitude(offset)
                            self.bend_switched=True
                            self.bend_fast=True
            if not matched and (x<.46 or self.bend_passed):
                found=self.bend_detect(obj,ds,self.bend_k,base)
                if found is not None and found[0]-x>.43:
                    nx,ny,no=found
                    if self.bend_next is None:
                        self.bend_next=found
                    else:
                        px,py,po=self.bend_next
                        if abs(nx-px)<.22 and abs(ny-py)<.12:
                            w=.48 if self.bend_confidence>.65 else .25
                            self.bend_next=(.55*px+.45*nx,.55*py+.45*ny,(1.-w)*po+w*no)
                        elif nx<px-.20:
                            self.bend_next=found
            if x<-.035:
                self.bend_passed=True
            if self.bend_passed:
                self.bend_exit+=ds
            if self.bend_next is not None and self.bend_passed:
                nx,ny,no=self.bend_next
                release=.035 if nx<1.02 else .065
                if x< -release or self.bend_exit>.085:
                    self.bend_accept((nx,ny),no)
                    side=self.bend_side
        x,y=self.bend_post
        if x<-.87 or self.bend_exit>.94:
            self.bend_mode=False
            self.bend_side=0
            self.bend_candidate=None
            self.bend_count=0
            self.bend_next=None
            self.bend_post=None
            self.bend_history.clear()
            return None
        progress=min(x,-self.bend_exit) if self.bend_passed else x
        u=max(0.,min(1.,(progress+.61)/.43))
        goal=self.bend_shift*u*u*(3.-2.*u)
        target,guard=self.bend_preview(goal,base)
        urgent=self.bend_fast and x>.12 and not self.bend_passed
        if x>.105 and not self.bend_passed:
            wanted=.250-.029*max(0.,min(1.,(.43-x)/.29))
            denom=max(.068,x*x+y*y-wanted*wanted)
            required=2.*(side*y+wanted)/denom
            if x<.25:
                required-=max(0.,(.25-x)*3.4)
            target=side*max(side*target,required)
        if progress<-.32:
            blend=min(1.,(-progress-.32)/.44)
            target=(1.-blend)*target+blend*base
        target=side*min(side*target,guard)
        limit=4.15 if urgent else 3.45
        target=max(-limit,min(limit,target))
        rate=1.65 if urgent or abs(guard)<1. else 1.20
        if not initial:
            target=max(self.bend_k-rate,min(self.bend_k+rate,target))
        speed=7.15 if abs(target)<1.35 else 6.35
        if urgent or abs(target)>2.55:
            speed=5.85
        if not self.bend_passed and x<.53 and (abs(target)>1.7 or guard<.7):
            speed=min(speed,5.55)
        self.bend_k=float(target)
        self.curvature=float(target/1.09)
        self.last_speed=speed
        turn=.084*target
        return float(speed*(1.+turn)),float(speed*(1.-turn))

    def next_post(self,rgb,ds):
        obj=self.cylinder(rgb)
        if obj is None:
            self.confirm=0
            self.candidate=None
            return
        x,y=obj
        line=self.road_line(rgb,self.side)
        if line is None:
            self.confirm=0
            self.candidate=None
            return
        d,m=line
        if self.last_line is not None:
            pd,pm=self.last_line
            if abs(d-pd)>.10 or abs(m-pm)>.25:
                self.confirm=0
                self.candidate=None
                return
        norm=(1+m*m)**.5
        offset=(y-d-m*x)/norm
        distance=(x+m*y)/norm
        if abs(offset)>.255 or distance<.46 or abs(m)>.65:
            self.confirm=0
            self.candidate=None
            return
        if self.candidate is not None:
            old_x,old_offset=self.candidate
            if abs(distance-old_x+ds)>.20 or abs(offset-old_offset)>.055:
                self.confirm=0
        self.candidate=(distance,offset)
        self.confirm+=1
        if self.confirm<2:
            return
        offset=.5*(offset+old_offset)
        distance=.5*(distance+old_x-ds)
        gap=distance-self.travel
        if gap>.40:
            if self.pending is None:
                self.pending=(distance,offset,1)
            else:
                px,py,n=self.pending
                if abs(px-distance)<.19 and abs(py-offset)<.065:
                    weight=1./min(4,n+1)
                    self.pending=(px+weight*(distance-px),py+weight*(offset-py),n+1)
                elif distance<px-.19:
                    self.pending=(distance,offset,1)
        self.confirm=0
        self.candidate=None

    def advance_post(self):
        distance,offset,_=self.pending
        self.pending=None
        close=max(0.,min(1.,(1.18-distance)/.42))
        threshold=.035+.036*close
        switch=self.side*offset>threshold
        if switch:
            self.side=-self.side
        if self.side*offset>0.:
            magnitude=min(.284,.248+.85*self.side*offset)
        else:
            magnitude=max(.12,.254-.73*min(.18,abs(offset)))
            if switch:
                magnitude=max(.115,magnitude-.022*close)
        self.shift=self.side*magnitude
        self.travel=distance
        self.urgent=switch and distance<.99
        self.confirm=0
        self.candidate=None

    def step(self,rgb):
        previous_speed=self.last_speed
        left,right=self.follow(rgb)
        self.last_speed=.5*(left+right)
        ds=.0045*previous_speed
        base=float(self.curvature or 0.)*1.09
        if self.bend_mode:
            result=self.bend_drive(rgb,ds,base)
            if result is not None:
                return result
            return left,right
        if self.side==0:
            self.bend_history.append(base)
            obj=self.cylinder(rgb)
            if obj is not None:
                trial=self.road_line(rgb,0)
                bending=(len(self.bend_history)>=3 and abs(float(np.median(self.bend_history)))>.34)
                if trial is not None:
                    bending=bending or abs(trial[1])>.245 or abs(trial[0])>.085
                elif abs(base)>.28:
                    bending=True
                if bending or self.bend_candidate is not None:
                    self.bend_boundaries(rgb)
                    accurate=self.cylinder(rgb,True)
                    detection=self.bend_detect(accurate if accurate is not None else obj,ds,base,base)
                    self.confirm=0
                    self.candidate=None
                    if detection is not None:
                        bx,by,bo=detection
                        self.bend_k=base
                        self.bend_accept((bx,by),bo)
                        return self.bend_drive(rgb,0.,base,True)
                    return left,right
            elif self.bend_candidate is not None:
                self.bend_candidate=None
                self.bend_count=0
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
            distance=(x+m*y)/norm
            if abs(offset)>.275 or distance<.46 or abs(m)>.65:
                self.confirm=0
                return left,right
            if self.candidate is not None:
                old_x,old_offset=self.candidate
                if abs(distance-old_x+ds)>.23 or abs(offset-old_offset)>.065:
                    self.confirm=0
            self.candidate=(distance,offset)
            self.confirm+=1
            if self.confirm<2:
                return left,right
            offset=.5*(offset+old_offset)
            self.side=-1 if offset>0 else 1
            self.pending=None
            self.urgent=False
            self.shift=self.side*max(.12,.254-.73*min(.18,abs(offset)))
            self.travel=.5*(distance+old_x-ds)
            self.confirm=0
            self.candidate=None
            self.last_line=line
            self.prev_m=None
            self.prev_k=0.
            self.lost=0
            self.bias_est=0.
            ds=0.
        else:
            heading=self.last_line[1] if self.last_line is not None else 0.
            forward=ds/(1+heading*heading)**.5
            self.travel-=forward
            if self.pending is not None:
                px,py,n=self.pending
                self.pending=(px-forward,py,n)
                if px-forward<.22:
                    self.pending=None
            if self.travel<.32:
                self.next_post(rgb,forward)
            if self.pending is not None:
                px,py,n=self.pending
                gap=px-self.travel
                release=.065 if gap>=1.02 else .035
                if self.travel < -release:
                    self.advance_post()
        if self.travel<-.98:
            self.side=0
            self.confirm=0
            self.candidate=None
            self.last_line=None
            self.prev_m=None
            self.lost=0
            return left,right
        line=self.road_line(rgb,self.side)
        if self.last_line is not None:
            pd,pm=self.last_line
            rotation=ds*(self.prev_k+self.bias_est)
            predicted_m=pm-rotation*(1+pm*pm)
            predicted_m=max(-1.,min(1.,predicted_m))
            predicted_d=(pd+ds*pm)*((1+predicted_m*predicted_m)/(1+pm*pm))**.5
            if line is not None:
                if abs(line[0]-predicted_d)>.095 or abs(line[1]-predicted_m)>.23:
                    line=None
        if line is None:
            self.lost+=1
            if self.last_line is None or self.lost>7:
                self.prev_m=None
                self.last_line=None
                return left,right
            d,m=predicted_d,predicted_m
            self.prev_m=None
        else:
            d,m=line
            self.lost=0
            if self.prev_m is not None and ds>.015:
                observed=(self.prev_m-m)/(ds*(1+self.prev_m*self.prev_m))-self.prev_k
                if abs(observed)<1.6:
                    self.bias_est=max(-.72,min(.72,.91*self.bias_est+.09*observed))
            self.prev_m=m
        self.last_line=(d,m)
        u=max(0.,min(1.,(self.travel+.69)/.39))
        goal=self.shift*u*u*(3.-2.*u)
        error=d/(1+m*m)**.5+goal
        fast_change=self.urgent and self.travel>.04
        if fast_change:
            k=30.*error+8.6*m-.90*self.bias_est
            limit=3.85
        else:
            k=20.*error+7.2*m-.85*self.bias_est
            limit=2.65
        self.curvature=max(-limit,min(limit,k))
        self.prev_k=self.curvature*1.09
        turn=self.prev_k*.084
        speed=6.6 if abs(self.curvature)>1.5 or self.lost else 7.3
        if fast_change and abs(self.curvature)>2.:
            speed=5.8
        self.last_speed=speed
        return float(speed*(1+turn)),float(speed*(1-turn))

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
