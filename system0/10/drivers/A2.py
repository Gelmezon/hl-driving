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
        self.pending_misses=0
        self.next_post=None
        self.pose=None
        self.prev_angle=None
        self.prev_k=0.
        self.bias_k=0.
        self.lost=0
        self.line_half=None
        self.line_widths=deque(maxlen=18)
        self.curvature = None
        self.ground = None
        self.half = .451
        self.width_history = deque(maxlen=60)
        self.cloud=deque(maxlen=16)
        self.arc=None
        self.motion=(0.,0.)
        self.bend_score=0
        self.bent=False
        self.tracks=[]
        self.active=None
        self.arc_side=0
        self.arc_goal=0.
        self.arc_return=False
        self.arc_conf=0
        self.wheel_bias=0.
        self.bias_samples=deque(maxlen=9)
        self.motion_hist=deque(maxlen=3)
        self.scan_rows=np.arange(51,105,2)
        self.scan_h=.127/(f*s+(self.scan_rows-59.5)*c)
        self.scan_x=.112+self.scan_h*(f*c-(self.scan_rows-59.5)*s)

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

    def estimate_bias(self,fresh):
        if len(self.cloud)<3 or len(self.motion_hist)<3:return
        travel=sum(self.motion_hist)
        if travel<.055:return
        old=self.cloud[-3]
        estimates=[]
        for sg in (-1,1):
            p=old[old[:,2]==sg,:2]
            q=fresh[fresh[:,2]==sg,:2]
            if len(p)<5 or len(q)<5:continue
            p=p[np.argsort(p[:,0])]
            for x,y in q:
                if x<.31 or x>.78:continue
                j=int(np.searchsorted(p[:,0],x))
                if j<1 or j>=len(p):continue
                x0,y0=p[j-1]
                x1,y1=p[j]
                if not .004<x1-x0<.105:continue
                m=(y1-y0)/(x1-x0)
                if abs(m)>1.45:continue
                delta=y0+m*(x-x0)-y
                arm=x+m*(y-.084)
                if arm<.27 or abs(delta)>.055:continue
                estimates.append(delta*.168/(travel*arm))
        if len(estimates)>=5:
            value=float(np.median(estimates))
            spread=float(np.median(np.abs(np.asarray(estimates)-value)))
            if spread<.047 and abs(value)<.19:
                self.bias_samples.append(value+self.wheel_bias)
                if len(self.bias_samples)>=3:
                    target=max(-.10,min(.10,float(np.median(self.bias_samples))))
                    self.wheel_bias+=.16*(target-self.wheel_bias)

    def observe_arc(self,rgb):
        ds,da=self.motion
        ca,sa=cos(da),sin(da)
        dx=ds*cos(.5*da)
        dy=ds*sin(.5*da)
        for p in self.cloud:
            x=p[:,0]-dx
            y=p[:,1]-dy
            p[:,0]=ca*x+sa*y
            p[:,1]=ca*y-sa*x
        for t in self.tracks:
            x,y=t[0]-dx,t[1]-dy
            t[0],t[1]=ca*x+sa*y,ca*y-sa*x
            t[4]+=1
        img=rgb[self.scan_rows].astype(np.int16)
        jumps=np.max(np.abs(np.diff(img,axis=1)),axis=2)>6
        grass=np.max(np.abs(img-self.ground),axis=2)<13
        pts=[]
        evidence=[]
        for sign in (-1,1):
            if sign<0:
                cut=1+np.argmax(jumps,axis=1)
                mask=grass[:,0]&jumps.any(axis=1)
            else:
                cut=159-np.argmax(jumps[:,::-1],axis=1)
                mask=grass[:,-1]&jumps.any(axis=1)
            x=self.scan_x[mask]
            y=((cut-80)*self.scan_h)[mask]
            if len(x)<2:continue
            ok=np.ones(len(x),dtype=bool)
            if len(x)>=4:
                slope=np.diff(y)/np.minimum(-.0001,np.diff(x))
                ok[1:-1]=(np.abs(slope[:-1])<2.3)|(np.abs(slope[1:])<2.3)
                ok[0]=abs(slope[0])<2.3
                ok[-1]=abs(slope[-1])<2.3
            x,y=x[ok],y[ok]
            if len(x)==0:continue
            pts.append(np.column_stack((x,y,np.full(len(x),sign))))
            if len(x)>=7 and np.ptp(x)>.35:
                z=x-x.mean()
                mat=np.column_stack((np.ones(len(x)),z,z*z))
                coef=np.linalg.lstsq(mat,y,rcond=None)[0]
                err=np.abs(mat@coef-y)
                good=err<.018
                if good.sum()>=7 and np.ptp(x[good])>.35:
                    coef=np.linalg.lstsq(mat[good],y[good],rcond=None)[0]
                    residual=float(np.median(np.abs(mat[good]@coef-y[good])))
                    sag=abs(coef[2])*np.ptp(x[good])**2*.25
                    kc=2*coef[2]/(1+coef[1]**2)**1.5
                    if residual<.009 and sag>max(.0065,2.1*residual) and .13<abs(kc)<3.5:
                        evidence.append(kc)
        fresh=np.vstack(pts) if pts else np.empty((0,3))
        self.estimate_bias(fresh)
        self.cloud.append(fresh)
        if self.arc is None:
            e,a,k=0.,0.,0.
            line=self.road_line(rgb,0)
            if line is not None:
                d,m=line
                e,a=d/(1+m*m)**.5,atan(m)
        else:
            e,a,k=self.arc
            e+=ds*sin(a-.5*da)
            a+=k*ds*cos(a)/max(.55,1+k*e)-da
        prior=np.array([e,a,k],dtype=float)
        data=[]
        weights=[]
        for age,p in enumerate(reversed(self.cloud)):
            use=(p[:,0]>-.13)&(p[:,0]<.88)
            if not use.any():continue
            q=p[use]
            data.append(q)
            weights.append((.88**age)/(1+6*np.maximum(0,q[:,0]-.48)**2))
        if data:
            x,y,sg=np.vstack(data).T
            weight=np.concatenate(weights)
            half=max(.434,min(.48,self.half))
            par=prior.copy()
            for iteration in range(4):
                e,a,k=par
                u=x*cos(a)+y*sin(a)
                v=y*cos(a)-x*sin(a)-e
                radial=.5*(u*u+v*v-half*half)
                err=v-k*radial-sg*half
                jac=np.column_stack((1-k*v,u*(1+k*e),radial))
                scale=.095 if iteration==0 else .038
                w=weight/(1+(err/scale)**2)
                reg=np.array([.45,.13,.007]) if self.arc is not None else np.array([.035,.015,.002])
                normal=jac.T@(jac*w[:,None])+np.diag(reg)
                rhs=jac.T@(w*err)+reg*(prior-par)
                delta=np.linalg.solve(normal,rhs)
                par+=np.clip(delta,[-.12,-.28,-.85],[.12,.28,.85])
                par=np.clip(par,[-.46,-1.1,-2.1],[.46,1.1,2.1])
            good=(np.abs(err)<.045)&(np.abs(u)<.82)
            if good.sum()>=5 and np.ptp(u[good])>.17:
                self.arc_conf=min(12,self.arc_conf+1)
                prior=par
            else:
                self.arc_conf=max(0,self.arc_conf-1)
        else:
            self.arc_conf=max(0,self.arc_conf-1)
        self.arc=tuple(float(v) for v in prior)
        e,a,k=self.arc
        if evidence and any(v*k>0 for v in evidence) and abs(k)>.105:
            self.bend_score=min(12,self.bend_score+2)
        else:
            self.bend_score=max(0,self.bend_score-1)
        if self.bend_score>=5 and self.arc_conf>=3:
            self.bent=True
        return fresh

    def local_post(self,x,y):
        e,a,k=self.arc
        u=x*cos(a)+y*sin(a)
        v=y*cos(a)-x*sin(a)-e
        den=((1-k*v)**2+(k*u)**2)**.5
        offset=(2*v-k*(v*v+u*u))/(1+den)
        if abs(k)>.025:
            dist=atan(k*u/max(.15,1-k*v))/k
        else:
            dist=u
        return dist,offset

    def edge_offset(self,x,y,prior):
        values=[]
        point=np.array([x,y])
        half=max(.434,min(.48,self.half))
        for age,p in enumerate(reversed(self.cloud)):
            if age>5:break
            for sign in (-1,1):
                q=p[p[:,2]==sign,:2]
                if len(q)<4:continue
                vec=q[1:]-q[:-1]
                length=np.sum(vec*vec,axis=1)
                f=np.sum((point-q[:-1])*vec,axis=1)/np.maximum(length,1e-8)
                near=q[:-1]+vec*np.clip(f,0.,1.)[:,None]
                dsq=np.sum((near-point)**2,axis=1)
                dsq[(length<.00002)|(length>.065)]=10.
                j=int(np.argmin(dsq))
                if dsq[j]>.55 or dsq[j]<.028:continue
                if (j==0 and f[j]<.05) or (j==len(vec)-1 and f[j]>.95):continue
                if abs(vec[j,1])>2.2*abs(vec[j,0]):continue
                estimate=sign*(half-float(dsq[j])**.5)
                if abs(estimate)<.245 and abs(estimate-prior)<.24:
                    values.append(estimate)
        if not values:return prior,0
        center=float(np.median(values))
        good=[v for v in values if abs(v-center)<.045]
        if not good:return prior,0
        strength=min(.88,.54+.075*len(good))
        return prior+strength*(float(np.mean(good))-prior),len(good)

    def observe_posts(self,rgb,fresh):
        obj=self.cylinder(rgb)
        if obj is not None and self.arc_conf>=2:
            x,y=obj
            dist,off=self.local_post(x,y)
            if .32<dist<1.68 and abs(off)<.46:
                off,support=self.edge_offset(x,y,off)
                match=None
                nearest=.235
                for t in self.tracks:
                    diff=((x-t[0])**2+(y-t[1])**2)**.5
                    if diff<nearest:
                        match=t
                        nearest=diff
                if match is None:
                    if abs(off)<.285:
                        self.tracks.append([x,y,off,1,0,support])
                else:
                    alpha=.54 if dist<1.05 else .31
                    match[0]+=alpha*(x-match[0])
                    match[1]+=alpha*(y-match[1])
                    beta=.55 if support>=2 else (.32 if dist<.93 else .17)
                    match[2]+=beta*max(-.14,min(.14,off-match[2]))
                    match[3]+=1
                    match[4]=0
                    match[5]=max(support,match[5]-1)
        self.tracks=[t for t in self.tracks if t is self.active or (t[0]>-.24 and t[4]<(32 if t[3]>=2 else 4))]
        for t in self.tracks:
            if t[3]<2 or t[4]==0:continue
            d,o=self.local_post(t[0],t[1])
            if .26<d<.95 and abs(o)<.32:
                refined,n=self.edge_offset(t[0],t[1],o)
                if n>=3 and abs(refined-t[2])<.145:
                    t[2]+=.24*(refined-t[2])
                    t[5]=n

    def arc_drive(self,left,right):
        e,a,k=self.arc
        options=[]
        for t in self.tracks:
            if t is self.active or t[3]<2:continue
            d,o=self.local_post(t[0],t[1])
            if .17<d<1.32 and abs(t[2])<.26 and (t[4]<10 or t[3]>=4):
                options.append((d,t))
        options.sort(key=lambda item:item[0])
        if self.active is not None:
            d,o=self.local_post(self.active[0],self.active[1])
            release=.19
            if options and options[0][0]<.92:release=.155
            if d < -release or self.active[0]<-.29:
                old=self.active
                self.tracks=[t for t in self.tracks if t is not old]
                self.active=None
                self.arc_return=True
            elif options and options[0][0]<d-.34 and options[0][1][3]>=3 and options[0][1][4]<3:
                self.active=None
                self.arc_return=False
                self.arc_side=0
        if self.active is None and options:
            d,t=options[0]
            if d<1.12 or self.arc_return:
                self.active=t
                off=t[2]
                keep=.032+.035*max(0.,min(1.,(.96-d)/.36))
                if not self.arc_side or not self.arc_return or self.arc_side*off>keep:
                    self.arc_side=-1 if off>0 else 1
                self.arc_return=False
        if self.active is not None:
            t=self.active
            d,observed=self.local_post(t[0],t[1])
            off=t[2]
            if .25<d<.84 and abs(observed-off)<.14:
                off+=.32*(observed-off)
            toward=self.arc_side*off
            away=-self.arc_side*e
            if toward>.055 and d>.67 and (away<.14 or (toward>.092 and d>.79)):
                if t[3]>=3 and (t[5]>=2 or d<.98):
                    self.arc_side=-self.arc_side
                    toward=-toward
            if toward<=0:
                mag=.246-.55*min(.18,-toward)
            else:
                mag=min(.282,.246+.88*toward)
            if .13<d<.66 and t[3]>=3:
                needed=.233+self.arc_side*observed
                if needed>mag:
                    mag+=min(.038,.80*(needed-mag))
            self.arc_goal=self.arc_side*min(.285,mag)
        elif self.arc_return:
            self.arc_goal=0.
            if abs(e)<.052 and abs(a)<.135:
                self.arc_return=False
                self.arc_side=0
                self.curvature=max(-2.,min(2.,k+10*e+4*a))
        else:
            return left,right
        goal=self.arc_goal
        error=e+goal
        kt=k/max(.57,1-k*goal)
        look=.355
        if self.active is not None and d>0 and abs(error)>.19:
            look=.325
        if self.arc_conf<3:look=.405
        ang=kt*look
        if abs(ang)>.001:
            forward=sin(ang)/kt
            lateral=error+(1-cos(ang))/kt
        else:
            forward=look
            lateral=error
        y=forward*sin(a)+lateral*cos(a)
        command=2*y/(forward*forward+lateral*lateral)
        if self.active is not None and d>.08:
            urgency=max(0.,min(1.,(.99-d)/.37))
            crossing=max(0.,min(1.,(abs(error)-.12)/.15))
            weight=urgency*(.28+.72*crossing)
            heading=atan((3.25+.65*urgency)*error)
            response=kt+6.5*(a+heading)
            command+=weight*(response-command)
            if .15<d<.64 and self.active[3]>=3:
                side=self.arc_side
                projected=side*(-e-observed-d*sin(a))
                deficit=.222-projected
                if deficit>0 and side*(-e)<.275:
                    boost=min(1.65,1.5*deficit/max(.065,d*d))
                    command+=side*boost*min(1.,(.64-d)/.17)
        if abs(e)>.245 and e*sin(a)>0:
            command+=max(-1.75,min(1.75,17*(e-(.245 if e>0 else -.245))+2.6*sin(a)))
        bias=self.wheel_bias/.168
        command=(command-bias)/max(.9,1.+.084*bias)
        limit=4.35 if abs(error)>.18 else 3.55
        command=max(-limit,min(limit,command))
        self.curvature=command
        speed=6.85 if abs(command)<2.65 else 6.15
        turn=.084*command
        return speed*(1+turn),speed*(1-turn)

    def step(self,rgb):
        left,right=self.follow(rgb)
        fresh=self.observe_arc(rgb)
        self.observe_posts(rgb,fresh)
        if self.bent:
            if self.side:
                self.side=0
                self.confirm=0
                self.candidate=None
                self.prev_angle=None
            left,right=self.arc_drive(left,right)
        else:
            left,right=self.legacy(rgb,left,right)
        left=max(-11.,min(11.,float(left)))
        right=max(-11.,min(11.,float(right)))
        actual_left=left*(1.+self.wheel_bias)
        self.motion=(.00225*(actual_left+right),.0045*(actual_left-right)/.168)
        self.motion_hist.append(.0045*left)
        return left,right

    def legacy(self,rgb,left,right):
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
            self.pending=None
            self.pending_count=0
            self.pending_misses=0
            self.next_post=None
            self.pose=(d/norm,atan(m))
            self.prev_angle=None
            self.prev_k=0.
            self.lost=0
        # Estimate forward travel from the observed differential wheel error.
        wheel_error=max(-.10,min(.10,.168*self.bias_k))
        ds=.0045*7.*(1.+.5*wheel_error*(1.+.084*self.prev_k))
        line=self.road_line(rgb,self.side)
        e,a=self.pose
        if self.prev_angle is not None:
            a-=.0045*7.*(self.prev_k+self.bias_k*(1.+.084*self.prev_k))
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
                    residual=((self.prev_angle-measured_a)/(.0045*7.)-self.prev_k)/(1.+.084*self.prev_k)
                    self.bias_k=.92*self.bias_k+.08*max(-.85,min(.85,residual))
                e=.75*measured_e+.25*e
                a=.75*measured_a+.25*a
                accepted=True
        self.lost=0 if accepted else self.lost+1
        self.pose=(e,a)
        # Observe subsequent posts even while passing the active one.
        if self.travel<.86 and self.lost<=3:
            obj=self.cylinder(rgb)
            observed=False
            if obj is not None:
                x,y=obj
                dist=x*cos(a)+y*sin(a)
                offset=y*cos(a)-x*sin(a)-e
                if (.38<dist<1.85 and abs(offset)<.26 and
                        dist-self.travel>.46):
                    observed=True
                    self.pending_misses=0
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
                self.pending_misses+=1
                if self.pending_misses>2:
                    self.pending=None
                    self.pending_count=0
        # For tight spacing, begin the steering response a little earlier.
        release=.185
        if self.next_post is not None:
            gap=self.next_post[0]-self.travel
            release-=.035*max(0.,min(1.,(1.02-gap)/.28))
        if self.next_post is not None and self.travel < -release:
            nd,no=self.next_post
            if nd>.16:
                # A short gap makes crossing the centreline expensive.
                # Retain the current side when there is room to pass there.
                short=max(0.,min(1.,(1.08-nd)/.48))
                keep_limit=.034+.041*short
                if self.side*no>keep_limit:
                    self.side=-self.side
                toward=self.side*no
                if toward>0.:
                    clearance=min(.294,.244+.96*toward)
                else:
                    clearance=.241-.42*min(.17,-toward)
                self.shift=self.side*clearance
                self.travel=nd
            self.next_post=None
            self.pending=None
            self.pending_count=0
            self.pending_misses=0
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
            # Extra authority for crossing from one side to the other.
            crossing=max(0.,min(1.,(abs(error)-.25)/.12))
            crossing*=max(0.,min(1.,(.9-self.travel)/.28))
            k=(26.+4.*crossing)*error+(7.8+.5*crossing)*a-self.bias_k
            limit=3.25+.45*crossing
        else:
            k=21.*error+7.*a-self.bias_k
            limit=2.85
        self.prev_k=max(-limit,min(limit,k))
        self.prev_angle=a
        self.curvature=self.prev_k
        turn=self.prev_k*.084
        return 7.*(1+turn),7.*(1-turn)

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
