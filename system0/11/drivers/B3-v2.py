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
        self.arc=np.zeros(3,dtype=float)
        self.arc_age=0
        self.arc_bad=0
        self.bend=0.
        self.signed_bend=0.
        self.bend_history=deque(maxlen=7)
        self.approach_bend=0.
        self.wheel_k=0.
        self.arc_bias=0.
        self.arc_mode=False
        self.arc_seen=None
        self.arc_post=None
        self.arc_next=None
        self.arc_side=0
        self.arc_shift=0.
        self.arc_switch=False
        self.local_post=None
        self.local_hits=0
        self.local_misses=0
        self.guard_side=0
        self.guard_peak=0.
        self.camera_f=80./tan(.84)
        self.alt_post=None
        self.alt_hits=0
        f=self.camera_f
        c,s=cos(.23),sin(.23)
        rr=np.arange(44,57,dtype=float)
        self.rect_rows=rr.astype(int)[:,None]
        self.rect_scale=f*c+(59.5-rr)*s
        self.rect_f=f*c+10.*s
        cols=np.arange(160,dtype=float)-79.5
        self.rect_cols=np.clip(np.rint(79.5+cols[None,:]*self.rect_scale[:,None]/self.rect_f),0,159).astype(int)

    @staticmethod
    def cylinder(rgb):
        # A vertical cylinder starts near the horizon. Both silhouettes
        # must persist down the image, ending at a plausible footprint.
        a=rgb[43:73].astype(np.int16)
        gradients=np.max(np.abs(np.diff(a[:8],axis=1)),axis=2)
        counts=(gradients>7).sum(axis=0)
        cuts=np.flatnonzero(counts>=5)+1
        best=None
        if len(cuts)>38:
            return None
        for i,l in enumerate(cuts):
            for r in cuts[i+1:]:
                w=r-l
                if w<7 or w>24 or abs((r+l)/2-80)>49:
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

    @staticmethod
    def arc_coordinates(x,y,model):
        e,a,k=model
        t=x*cos(a)+y*sin(a)
        n=y*cos(a)-x*sin(a)-e
        r2=t*t+n*n
        z=np.sqrt(np.maximum(.015,1.-2.*k*n+k*k*r2))
        lateral=(2.*n-k*r2)/(1.+z)
        if abs(k)<.001:
            return t,lateral
        return np.arctan2(k*t,1.-k*n)/k,lateral

    def observe_arc(self,rgb,ds):
        e,a,k=self.arc
        speed_ratio=cos(a)/max(.55,1.+k*e)
        advance=ds*max(.5,min(1.6,speed_ratio))
        da=k*advance-ds*(self.wheel_k+self.arc_bias)
        prior=np.array([e+ds*sin(a+.5*da),a+da,k])
        prior=np.clip(prior,[-.4,-.95,-1.65],[.4,.95,1.65])
        img=rgb[self.lane_rows].astype(np.int16)
        ground=np.max(np.abs(img-self.ground),axis=2)<13
        jumps=np.max(np.abs(np.diff(img,axis=1)),axis=2)>6
        xx=[]
        yy=[]
        ss=[]
        for sign in (-1,1):
            if sign<0:
                mask=ground[:,:-1] & ~ground[:,1:] & jumps
            else:
                mask=ground[:,1:] & ~ground[:,:-1] & jumps
            rr,cc=np.nonzero(mask)
            if not len(rr):continue
            x=self.lane_x[rr]
            y=(cc+1.-80.)*self.lane_h[rr]
            along,lat=self.arc_coordinates(x,y,prior)
            err=np.abs(lat-sign*self.half)
            gate=.29 if self.arc_age<4 or self.arc_bad>6 else .105
            good=(err<gate+.055*x*x)&(along>.035)&(along<1.15)&(x<.96)
            if not good.any():continue
            indices=np.flatnonzero(good)
            order=indices[np.argsort(err[indices])]
            _,first=np.unique(rr[order],return_index=True)
            take=order[first]
            xx.extend(x[take])
            yy.extend(y[take])
            ss.extend([sign]*len(take))
        if len(xx)<5 or np.ptp(xx)<.105:
            self.arc_bad+=1
            self.arc=prior
            self.bend*=.96
            self.signed_bend*=.96
            return advance
        x=np.asarray(xx)
        y=np.asarray(yy)
        side=np.asarray(ss)
        model=prior.copy()
        fresh=self.arc_age<4 or self.arc_bad>6
        reg=np.array([.024,.003,.00055] if fresh else [.28,.022,.0016])
        if len(x)<10:reg*=1.65
        for iteration in range(4):
            e,a,k=model
            t=x*cos(a)+y*sin(a)
            n=y*cos(a)-x*sin(a)-e
            r2=t*t+n*n
            z=np.sqrt(np.maximum(.035,1.-2.*k*n+k*k*r2))
            lat=(2.*n-k*r2)/(1.+z)
            residual=lat-side*self.half
            jac=np.column_stack(((k*n-1.)/z,-t*(1.+k*e)/z,-.5*(r2-lat*lat)/z))
            scale=.055 if fresh and iteration<2 else .018
            weight=1./(1.+(residual/scale)**2)
            weight*=np.clip(1.45-x,.45,1.)
            normal=jac.T@(weight[:,None]*jac)+np.diag(reg)
            rhs=jac.T@(weight*residual)+reg*(model-prior)
            delta=np.linalg.solve(normal,rhs)
            model-=np.clip(delta,[-.12,-.28,-.65],[.12,.28,.65])
            model=np.clip(model,[-.4,-.95,-1.65],[.4,.95,1.65])
        along,lat=self.arc_coordinates(x,y,model)
        good=np.abs(lat-side*self.half)<.028
        if good.sum()<5 or np.ptp(x[good])<.095 or not np.isfinite(model).all():
            self.arc_bad+=1
            self.arc=prior
            self.bend*=.96
            self.signed_bend*=.96
            return advance
        if not fresh and ds>.018 and self.arc_bad==0:
            correction=float(model[1]-prior[1])
            if abs(correction)<.055:
                self.arc_bias=float(np.clip(self.arc_bias-.065*correction/ds,-.65,.65))
        self.arc=model
        self.arc_age+=1
        self.arc_bad=0
        measured=float(model[2])
        self.bend=.78*self.bend+.22*abs(measured)
        self.signed_bend=.78*self.signed_bend+.22*measured
        self.bend_history.append(measured)
        if not self.side and not self.arc_mode:
            self.approach_bend=max(.92*self.approach_bend,abs(self.signed_bend))
        return advance

    def curved_approach(self):
        if self.bend<=.155 or len(self.bend_history)<4:
            return False
        median=float(np.median(self.bend_history))
        signed=abs(self.signed_bend)
        coherent=abs(median)>.115 and median*self.signed_bend>0.
        if self.side and self.approach_bend<.105:
            return coherent and signed>.235 and abs(median)>.25
        return (coherent and signed>.105) or self.bend>.34

    @staticmethod
    def fuse_post(track,distance,offset):
        if track is None:return [distance,offset,1]
        px,py,n=track
        if abs(distance-px)>.25 or abs(offset-py)>.16:
            return track
        weight=max(1./min(5,n+1),.36 if distance<.95 else .18)
        return [px+weight*(distance-px),py+weight*(offset-py),n+1]

    def choose_arc_side(self,post,previous):
        distance,offset,_=post
        if previous and previous*offset<(.055 if distance<1.05 else .032):
            return previous
        if abs(offset)<.018:
            return -1 if self.arc[2]>0 else 1
        return -1 if offset>0 else 1

    def arc_control(self,rgb,advance):
        if self.arc_post is not None:self.arc_post[0]-=advance
        if self.arc_next is not None:self.arc_next[0]-=advance
        if self.arc_seen is not None:self.arc_seen[0]-=advance
        obj=self.cylinder(rgb)
        valid=False
        if obj is not None and self.arc_age>=4 and self.arc_bad<=2:
            x,y=obj
            distance,offset=self.arc_coordinates(x,y,self.arc)
            distance,offset=float(distance),float(offset)
            valid=.40<distance<1.72 and abs(offset)<.305
        if valid:
            old=self.arc_seen
            if old is None or abs(old[0]-distance)>.22 or abs(old[1]-offset)>.095:
                self.arc_seen=[distance,offset,1]
            else:
                self.arc_seen=self.fuse_post(old,distance,offset)
            if self.arc_mode:
                current=self.arc_post
                if abs(current[0]-distance)<.26 and abs(current[1]-offset)<.16:
                    self.arc_post=self.fuse_post(current,distance,offset)
                elif distance-current[0]>.45 and self.arc_seen[2]>=2:
                    if self.arc_next is None or distance<self.arc_next[0]-.25:
                        self.arc_next=self.arc_seen.copy()
                    else:
                        self.arc_next=self.fuse_post(self.arc_next,distance,offset)
            elif self.arc_seen[2]>=2 and self.curved_approach() and abs(self.arc_seen[1])<.265:
                self.arc_mode=True
                self.arc_post=self.arc_seen.copy()
                self.arc_next=None
                self.arc_side=self.choose_arc_side(self.arc_post,0)
                if self.side and self.arc_post[0]<.82:
                    self.arc_side=self.side
                self.arc_switch=False
                self.arc_shift=0.
                self.side=0
                self.pending=None
                self.last_line=None
                self.prev_m=None
                self.confirm=0
                self.candidate=None
        else:
            self.arc_seen=None
        if not self.arc_mode:return None
        if self.arc_next is not None and self.arc_post[0]<-.065:
            previous=self.arc_side
            self.arc_post=self.arc_next
            self.arc_next=None
            self.arc_side=self.choose_arc_side(self.arc_post,previous)
            self.arc_switch=self.arc_side!=previous
            self.arc_shift=0.
        distance,offset,n=self.arc_post
        if distance<-.94:
            self.arc_mode=False
            self.arc_post=None
            self.arc_next=None
            self.arc_seen=None
            self.arc_side=0
            self.last_line=None
            self.confirm=0
            self.candidate=None
            self.approach_bend=abs(self.signed_bend)
            return None
        if distance>.91 and self.arc_side*offset>.047 and n>=3:
            self.arc_side=-self.arc_side
            self.arc_switch=True
        side=self.arc_side
        e,a,k=self.arc
        central=max(0.,1.-abs(offset)/.105)
        confidence=max(0.,min(1.,(self.bend-.13)/.22))
        extra=.016*central*confidence
        cap=min(.275,max(.248,self.half-.174))
        magnitude=max(.112,min(cap,.252+.81*side*offset+extra))
        if distance>.45 or self.arc_shift==0.:
            self.arc_shift=side*magnitude
        u=max(0.,min(1.,(distance+.69)/.40))
        goal=self.arc_shift*u*u*(3.-2.*u)
        error=e+goal
        feed=k/max(.58,1.-k*goal)
        urgent=self.arc_switch and distance>.06 and distance<1.12
        if urgent:
            target=feed+32.*error+9.1*a-self.arc_bias
            limit=4.15
        else:
            target=feed+23.*error+7.9*a-self.arc_bias
            limit=3.25
        if self.arc_bad<=2:
            projected=-e-.14*sin(a)
            footprint=.098*abs(cos(a))+.104*abs(sin(a))
            clearance=min(.44,self.half)-footprint-abs(projected)
            if clearance<.062 and abs(projected)>.18:
                outward=1. if projected>0. else -1.
                inward=min(1.35,23.*(.062-clearance))
                target-=outward*inward
        if self.arc_bad>3:
            target=.7*target+.3*self.wheel_k
        target=float(np.clip(target,-limit,limit))
        self.curvature=target/1.09
        speed=7.25 if abs(target)<1.65 else 6.45
        if urgent and abs(target)>2.:speed=5.9
        if self.arc_bad>3:speed=5.8
        turn=.084*target
        return float(speed*(1.+turn)),float(speed*(1.-turn))

    def close_cylinder(self,rgb,pred):
        # Tangent rays measure the circular cross section independently
        # of the road fit. Verify the projected ground contact as well.
        f=self.camera_f
        c,s=cos(.23),sin(.23)
        strip=rgb[44:56].astype(np.int16)
        delta=np.max(np.abs(np.diff(strip,axis=1)),axis=2)
        votes=(delta>6).sum(axis=0)
        cuts=np.flatnonzero(votes>=8)+1
        if len(cuts)<2 or len(cuts)>54:return None
        focal=f*c+(59.5-49.5)*s
        angles=np.arctan((cuts-80.)/focal)
        image=rgb[50:119].astype(np.int16)
        vertical=np.max(np.abs(np.diff(image,axis=0)),axis=2)
        best=None
        for i,l in enumerate(cuts):
            for j in range(i+1,len(cuts)):
                r=cuts[j]
                w=r-l
                if w<16:continue
                if w>85:break
                theta=.5*float(angles[j]+angles[i])
                alpha=.5*float(angles[j]-angles[i])
                radius=.072/sin(alpha)
                dx=radius*cos(theta)
                x=.112+dx
                y=radius*sin(theta)
                if not (.255<x<.79 and abs(y)<.39):continue
                if pred is not None and pred[0]>.26:
                    if abs(x-pred[0])>.145 or abs(y-pred[1])>.105:continue
                front=dx-.072*cos(theta)
                row=59.5+f*(.127*c-front*s)/(front*c+.127*s)
                if row<57 or row>115:continue
                mid=int(round(80.+(f*c-(row-59.5)*s)*tan(theta)))
                span=max(2,int(.19*w))
                a,b=max(0,mid-span),min(160,mid+span+1)
                if b-a<4:continue
                lo=max(0,int(row)-55)
                hi=min(len(vertical),int(row)-45)
                if hi<=lo:continue
                profile=np.median(vertical[lo:hi,a:b],axis=1)
                idx=int(np.argmax(profile))
                strength=float(profile[idx])
                bottom=51+lo+idx
                if strength<6 or abs(bottom-row)>4.6:continue
                core=strip[:,l+2:r-2]
                if np.median(np.max(np.ptp(core,axis=0),axis=1))>15:continue
                v=bottom-59.5
                depth=.127*(f*c-v*s)/(f*s+v*c)+.072*cos(theta)
                dx=.6*dx+.4*depth
                x=.112+dx
                y=dx*tan(theta)
                score=float(votes[l-1]+votes[r-1])+.07*min(60.,strength)-1.4*abs(bottom-row)+.055*w
                if pred is not None:
                    score-=65.*abs(x-pred[0])+85.*abs(y-pred[1])
                if best is None or score>best[0]:best=(score,x,y)
        return None if best is None else best[1:]

    def rectified_cylinder(self,rgb,pred):
        # A vertical silhouette follows a constant horizontal bearing.
        # Resample the upper strip before counting edge support, allowing
        # small rasterisation shifts and weak contrast on a shaded side.
        f=self.camera_f
        c,s=cos(.23),sin(.23)
        band=rgb[self.rect_rows,self.rect_cols].astype(np.int16)
        grad=np.max(np.abs(np.diff(band,axis=1)),axis=2)
        spread=grad.copy()
        spread[:,1:]=np.maximum(spread[:,1:],grad[:,:-1])
        spread[:,:-1]=np.maximum(spread[:,:-1],grad[:,1:])
        support=(spread>5).sum(axis=0)
        direct=(grad>5).sum(axis=0)
        strength=np.minimum(grad,45).sum(axis=0)
        quality=4.*support+3.*direct+.055*strength
        possible=np.flatnonzero((support>=9)&(direct>=3))
        if len(possible)<2 or len(possible)>68:return None
        peaks=[]
        for idx in possible[np.argsort(-quality[possible])]:
            if all(abs(int(idx)-p)>2 for p in peaks):
                peaks.append(int(idx))
            if len(peaks)>=16:break
        cuts=sorted(p+1 for p in peaks)
        if len(cuts)<2:return None
        angles=np.arctan((np.asarray(cuts,dtype=float)-80.)/self.rect_f)
        im=rgb.astype(np.int16)
        vertical=np.max(np.abs(np.diff(im[50:],axis=0)),axis=2)
        best=None
        for i,l in enumerate(cuts):
            for j in range(i+1,len(cuts)):
                r=cuts[j]
                w=r-l
                if w<15:continue
                if w>100:break
                theta=.5*float(angles[i]+angles[j])
                alpha=.5*float(angles[j]-angles[i])
                rho=.072/sin(alpha)
                dx=rho*cos(theta)
                x=.112+dx
                y=rho*sin(theta)
                if not (.285<x<.805 and abs(y)<.365):continue
                if pred is not None and (abs(x-pred[0])>.115 or abs(y-pred[1])>.075):continue
                front=dx-.072*cos(theta)
                row=59.5+f*(.127*c-front*s)/(front*c+.127*s)
                if row<56 or row>116:continue
                core=band[1:10,l+2:r-2]
                if core.shape[1]<6:continue
                variation=np.max(np.ptp(core,axis=0),axis=1)
                if np.median(variation)>14 or np.mean(variation<20)<.62:continue
                # Check several points of the projected curved footprint.
                # For each azimuth the ray hits the near circle intersection.
                count=0
                errors=[]
                depths=[]
                contrasts=[]
                for fraction in (-.52,-.26,0.,.26,.52):
                    phi=theta+fraction*alpha
                    rel=phi-theta
                    disc=.072**2-(rho*sin(rel))**2
                    if disc<=0:continue
                    ray=rho*cos(rel)-disc**.5
                    z=ray*cos(phi)
                    expected=59.5+f*(.127*c-z*s)/(z*c+.127*s)
                    col=int(round(79.5+(f*c-(expected-59.5)*s)*tan(phi)))
                    if col<2 or col>157:continue
                    lo=max(0,int(expected)-55)
                    hi=min(len(vertical),int(expected)-44)
                    if hi<=lo:continue
                    profile=np.median(vertical[lo:hi,col-1:col+2],axis=1)
                    ix=int(np.argmax(profile))
                    contrast=float(profile[ix])
                    bottom=51+lo+ix
                    if contrast<5 or abs(bottom-expected)>5.2:continue
                    v=bottom-59.5
                    measured=.127*(f*c-v*s)/(f*s+v*c)
                    depths.append(dx+measured-z)
                    contrasts.append(min(50.,contrast))
                    errors.append(bottom-expected)
                    count+=1
                if count<4:continue
                err=float(np.median(errors))
                if abs(err)>4.3 or np.median(np.abs(np.asarray(errors)-err))>2.1:continue
                depth=float(np.median(depths))
                if abs(depth-dx)>.085:continue
                dx=.48*dx+.52*depth
                x=.112+dx
                y=dx*tan(theta)
                score=.12*float(quality[l-1]+quality[r-1])+2.2*count+.08*float(np.median(contrasts))-1.5*abs(err)+.035*w
                if pred is not None:
                    score-=75.*abs(x-pred[0])+100.*abs(y-pred[1])
                if best is None or score>best[0]:best=(score,x,y)
        return None if best is None else best[1:]

    def move_local(self,point,ds):
        x,y=point
        rotation=ds*(self.wheel_k+self.arc_bias)
        dx=x-ds*cos(.5*rotation)
        dy=y-ds*sin(.5*rotation)
        return dx*cos(rotation)+dy*sin(rotation),dy*cos(rotation)-dx*sin(rotation)

    @staticmethod
    def swept_margin(x,y,k,reach):
        # Sample the post in the moving rectangular body frame, including
        # both front and rear corners during a turn.
        best=1.
        for i in range(1,12):
            length=reach*i/11.
            angle=k*length
            ca,sa=cos(angle),sin(angle)
            if abs(k)<.0001:
                px=x-length
                py=y
            else:
                px=x*ca+y*sa-sa/k
                py=y*ca-x*sa+(1.-ca)/k
            dx=max(0.,abs(px)-.104)
            dy=max(0.,abs(py)-.098)
            best=min(best,(dx*dx+dy*dy)**.5-.072)
        return best

    def protect_post(self,rgb,ds,left,right):
        pred=self.local_post
        if pred is not None:
            pred=self.move_local(pred,ds)
            if pred[0]<-.12 or abs(pred[1])>.48:
                pred=None
                self.local_hits=0
                self.guard_side=0
                self.guard_peak=0.
        obs=self.close_cylinder(rgb,pred) if pred is None or pred[0]>.255 else None
        alternate=False
        if self.alt_post is not None:
            self.alt_post=self.move_local(self.alt_post,ds)
        if obs is None and (pred is None or pred[0]>.27):
            alt=self.rectified_cylinder(rgb,pred)
            if alt is not None:
                old=self.alt_post
                if old is not None and abs(old[0]-alt[0])<.075 and abs(old[1]-alt[1])<.045:
                    self.alt_hits+=1
                    alt=(.38*old[0]+.62*alt[0],.38*old[1]+.62*alt[1])
                else:
                    self.alt_hits=1
                self.alt_post=alt
                matched=pred is not None and self.local_hits>=2 and abs(pred[0]-alt[0])<.055 and abs(pred[1]-alt[1])<.034
                if self.alt_hits>=2 or matched:
                    obs=alt
                    alternate=True
            else:
                self.alt_post=None
                self.alt_hits=0
        elif obs is not None:
            self.alt_post=obs
            self.alt_hits=1
        if obs is not None:
            if pred is None or abs(obs[0]-pred[0])>.085 or abs(obs[1]-pred[1])>.055:
                self.local_hits=2 if alternate and self.alt_hits>=2 else 1
                self.guard_side=0
                self.guard_peak=0.
                pred=obs
            else:
                self.local_hits+=1
                weight=.55 if obs[0]<.52 else .38
                if alternate:weight=min(weight,.32)
                pred=(pred[0]+weight*(obs[0]-pred[0]),pred[1]+weight*(obs[1]-pred[1]))
            self.local_misses=0
        else:
            self.local_misses+=1
            if pred is not None and pred[0]>.40 and self.local_misses>3:
                retain=self.local_hits>=4 and pred[0]<.54 and self.local_misses<=6
                if not retain:
                    pred=None
                    self.local_hits=0
                    self.guard_side=0
                    self.guard_peak=0.
        self.local_post=pred
        if pred is None or self.local_hits<2:return left,right
        x,y=pred
        if x<.055 or x>.59:return left,right
        speed=.5*(left+right)
        nominal=(left-right)/max(.001,.168*speed)
        e,a,road=self.arc
        reliable=self.arc_age>=5 and self.arc_bad<=2
        along,offset=self.arc_coordinates(x,y,self.arc)
        if reliable and abs(offset)>.31 and not self.guard_side:return left,right
        actual=nominal+self.arc_bias
        reach=min(.34,max(.12,x+.035))
        sweep=1.
        if x<.465 and self.local_hits>=3:
            sweep=self.swept_margin(x,y,actual,reach)
        risk=sweep<.009 and (self.local_misses<=4 or self.local_hits>=5)
        if not self.guard_side:
            if x<.20 and not risk:return left,right
            if self.local_misses>3 and not (risk or (self.local_hits>=5 and self.local_misses<=6)):return left,right
            side=-1 if y>0. else 1
            planned=self.arc_side if self.arc_mode else self.side
            if abs(y)<.052:
                if reliable and abs(offset)>.045:
                    side=-1 if offset>0. else 1
                elif planned:
                    side=planned
            if reliable and side*offset>.131 and x>.46 and abs(y)<.085:
                side=-side
            lateral=-side*y
            base=float(road) if reliable else 0.
            effective=base+(actual-base)*max(.32,1.-1.13*x)
            preview=lateral+.5*side*effective*max(0.,x*x-.008)
            if not risk:
                if preview>=.183 or lateral>.235:return left,right
                if x>.48 and preview>.155:return left,right
            self.guard_side=side
            self.guard_peak=0.
        side=self.guard_side
        lateral=-side*y
        if x<.115:return left,right
        # Increase the reserve only after a substantial intervention or
        # a near-term collision predicted for the full rectangular body.
        clearance=.206
        if self.guard_peak>1.6:
            clearance+=.012*min(1.,(self.guard_peak-1.6)/1.8)
        if risk and x>.235:
            clearance=max(clearance,.215)
        denom=max(.044,x*x+y*y-clearance*clearance)
        required=2.*(clearance-lateral)/denom
        if x<.235:
            required=min(required,2.7)*max(0.,(x-.115)/.12)
        required=min(4.85,required)
        command=side*actual
        if risk and x>.15:
            # Search only toward the selected free side. Stop at the
            # smallest correction that clears the near swept footprint.
            candidate=command
            best_clear=sweep
            best_command=command
            for increment in (.28,.58,.93,1.35,1.85,2.45,3.15,3.95,4.85,5.9,7.1):
                candidate=min(4.85,command+increment)
                gap=self.swept_margin(x,y,side*candidate,reach)
                if gap>best_clear:
                    best_clear=gap
                    best_command=candidate
                if gap>=.023 or candidate>=4.85:break
            if best_clear>sweep+.003:
                required=max(required,best_command)
        if reliable:
            position=-e
            outward=side*(position-.15*sin(a))
            extent=.098*abs(cos(a))+.104*abs(sin(a))
            room=min(.44,self.half)-extent-outward
            if room<.108:
                required=min(required,max(-1.2,42.*(room-.035)))
        if command>=required:return left,right
        correction=required-command
        if correction<.08:return left,right
        self.guard_peak=max(self.guard_peak,correction)
        turn=float(np.clip(side*required-self.arc_bias,-4.95,4.95))
        if abs(turn)>3. or correction>2.4:
            speed=min(speed,5.85)
        elif abs(turn)>1.8:
            speed=min(speed,6.35)
        if risk and correction>1.35:
            speed=min(speed,5.35)
        self.curvature=turn/1.09
        if self.side and not self.arc_mode:self.prev_k=turn
        return speed*(1.+.084*turn),speed*(1.-.084*turn)

    def step(self,rgb):
        ds=.0045*self.last_speed
        left,right=self.drive(rgb)
        left,right=self.protect_post(rgb,ds,left,right)
        left=float(np.clip(left,-11.,11.))
        right=float(np.clip(right,-11.,11.))
        if not np.isfinite(left+right):
            left,right=0.,0.
        self.last_speed=.5*(left+right)
        self.wheel_k=(left-right)/max(.001,.084*(left+right))
        return left,right

    def drive(self,rgb):
        previous_speed=self.last_speed
        left,right=self.follow(rgb)
        self.last_speed=.5*(left+right)
        ds=.0045*previous_speed
        advance=self.observe_arc(rgb,ds)
        result=self.arc_control(rgb,advance)
        if result is not None:return result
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
