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
        self.cloud=[]
        self.tracks=[]
        self.arc=None
        self.bend=0.
        self.arc_mode=False
        self.active=None
        self.arc_side=0
        self.arc_goal=0.
        self.arc_bias=0.
        self.last_wheels=(0.,0.)
        self.old_scan=None
        self.scan_motion=0.
        self.arc_loss=0
        self.guard_tracks=[]
        self.guard_target=None
        self.guard_side=0
        self.guard_f=80/tan(.84)
        self.arc_rows=np.arange(49,96,2)
        self.arc_h=.127/(f*s+(self.arc_rows-59.5)*c)
        self.arc_x=.112+self.arc_h*(f*c-(self.arc_rows-59.5)*s)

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

    @staticmethod
    def clip(x,lo,hi):
        return max(lo,min(hi,float(x)))

    @staticmethod
    def move_points(p,ds,da):
        c,s=cos(da),sin(da)
        x=p[:,0].copy()-ds*cos(.5*da)
        y=p[:,1].copy()-ds*sin(.5*da)
        p[:,0]=c*x+s*y
        p[:,1]=c*y-s*x

    def boundary_scan(self,rgb):
        im=rgb[self.arc_rows].astype(np.int16)
        diff=np.max(np.abs(np.diff(im,axis=1)),axis=2)
        grass=np.max(np.abs(im-self.ground),axis=2)<13
        lum=im.mean(axis=2)
        change=np.diff(lum,axis=1)
        points=[]
        for sign in (-1,1):
            if sign<0:
                paint=(change>24)&grass[:,:-1]&(~grass[:,1:])
                jump=(diff>6)&grass[:,:-1]&(~grass[:,1:])
            else:
                paint=(change< -24)&grass[:,1:]&(~grass[:,:-1])
                jump=(diff>6)&grass[:,1:]&(~grass[:,:-1])
            for j in range(len(self.arc_rows)):
                cs=np.flatnonzero(paint[j])
                quality=1.
                if not len(cs):
                    if not grass[j,0 if sign<0 else -1]:continue
                    cs=np.flatnonzero(jump[j])
                    quality=.72
                if not len(cs):continue
                cut=1+int(cs[0 if sign<0 else -1])
                x=float(self.arc_x[j])
                y=float((cut-80)*self.arc_h[j])
                if abs(y)>1.25 or x>1.65:continue
                points.append((x,y,sign,quality))
        return np.asarray(points,dtype=float).reshape(-1,4)

    def measure_bias(self,scan,ds,da):
        if self.old_scan is not None:
            self.move_points(self.old_scan,ds,da)
            self.scan_motion+=ds
        if self.old_scan is None or self.scan_motion>=.19:
            errors=[]
            if self.old_scan is not None and self.scan_motion>.12:
                for sign in (-1,1):
                    old=self.old_scan[self.old_scan[:,2]==sign]
                    new=scan[scan[:,2]==sign]
                    if len(old)<4 or len(new)<4:continue
                    old=old[np.argsort(old[:,0])]
                    for x,y,_,q in new:
                        if x<.32 or x>.69:continue
                        j=int(np.searchsorted(old[:,0],x))
                        if j==0 or j>=len(old):continue
                        x0,y0=old[j-1,:2]
                        x1,y1=old[j,:2]
                        if x1-x0<.005 or x1-x0>.17:continue
                        m=(y1-y0)/(x1-x0)
                        if abs(m)>1.3:continue
                        predicted=y0+m*(x-x0)
                        arm=x+.5*self.scan_motion+m*y
                        if arm<.24:continue
                        err=(predicted-y)/(self.scan_motion*arm)
                        if abs(err)<1.35:errors.append(err)
                if len(errors)>=3:
                    correction=self.clip(np.median(errors),-.55,.55)
                    self.arc_bias=self.clip(self.arc_bias+.32*correction,-.62,.62)
            self.old_scan=scan.copy()
            self.scan_motion=0.

    @staticmethod
    def arc_distance(x,y,d,a,k):
        u=x*cos(a)+y*sin(a)
        v=y*cos(a)-x*sin(a)-d
        radius=np.sqrt(np.maximum(.025,(1.-k*v)**2+(k*u)**2))
        return (2.*v-k*(u*u+v*v))/(1.+radius)

    def fit_arc(self,p,initial,far=False):
        if len(p)<7:return None
        x,y,sign,q,age=p.T
        if far:
            weights=q*np.exp(-((x-.64)/.52)**2-2.8*age)
        else:
            weights=q*np.exp(-((x-.19)/.46)**2-1.45*age)
        good=weights>.055
        if good.sum()<7 or np.ptp(x[good])<.24:return None
        half=self.clip(self.half,.435,.475)
        d,a,k=initial
        for it in range(5):
            c,s=cos(a),sin(a)
            u=x*c+y*s
            v=y*c-x*s-d
            rad=np.sqrt(np.maximum(.035,(1.-k*v)**2+(k*u)**2))
            z=(2.*v-k*(u*u+v*v))/(1.+rad)
            residual=z-sign*half
            scale=.095 if it==0 else (.048 if it==1 else .026)
            w=weights/(1.+(residual/scale)**2)
            w*=np.where(1.-k*v>.08,1.,.08)
            jac=np.column_stack((-(1.-k*v)/rad,-u/rad,-.5*(u*u+v*v-z*z)/rad))
            lhs=jac.T@(w[:,None]*jac)
            rhs=-(jac.T@(w*residual))
            prior=np.array([.025,.012,.0025]) if not far else np.array([.09,.025,.0015])
            lhs+=np.diag(prior)
            rhs-=prior*(np.array([d,a,k])-np.asarray(initial))
            try:
                delta=np.linalg.solve(lhs,rhs)
            except np.linalg.LinAlgError:
                return None
            d=self.clip(d+self.clip(delta[0],-.115,.115),-.48,.48)
            a=self.clip(a+self.clip(delta[1],-.25,.25),-1.05,1.05)
            k=self.clip(k+self.clip(delta[2],-.65,.65),-2.05,2.05)
        err=np.abs(self.arc_distance(x,y,d,a,k)-sign*half)
        inlier=(err<.042)&good
        if inlier.sum()<6 or np.ptp(x[inlier])<.21:return None
        if weights[inlier].sum()<.40*weights.sum():return None
        return d,a,k

    def map_update(self,rgb):
        l,r=self.last_wheels
        ds=.0045*.5*(l*(1.+.168*self.arc_bias)+r)
        da=.0045*((l-r)/.168+l*self.arc_bias)
        retained=[]
        for p in self.cloud:
            self.move_points(p,ds,da)
            p[:,4]+=ds
            p=p[(p[:,0]>-.46)&(p[:,4]<1.05)]
            if len(p):retained.append(p)
        self.cloud=retained[-31:]
        scan=self.boundary_scan(rgb)
        self.measure_bias(scan,ds,da)
        if len(scan):self.cloud.append(np.column_stack((scan,np.zeros(len(scan)))))
        if self.arc is None:
            line=self.road_line(rgb,0) if self.side==0 else None
            if line is None:
                pred=(0.,0.,0.)
            else:
                b,m=line
                pred=(b/(1.+m*m)**.5,atan(m),0.)
        else:
            d,a,k=self.arc
            road_k=k/max(.5,1.+k*d)
            pred=(d+ds*sin(a-.5*da)+.5*road_k*ds*ds*cos(a)**2,
                  a+road_k*ds*cos(a)-da,k)
        near=far=None
        if self.cloud:
            p=np.concatenate(self.cloud,axis=0)
            near=self.fit_arc(p,pred)
            far=self.fit_arc(p,near if near is not None else pred,True)
        if near is not None:
            self.arc_loss=0
            if self.arc is None:
                self.arc=near
            else:
                self.arc=tuple(float(u+t*(v-u)) for u,v,t in zip(pred,near,(.82,.78,.58)))
        elif self.arc is not None:
            self.arc=pred
            self.arc_loss+=1
        elif far is not None:
            self.arc=far
        if self.arc is not None:
            k=self.arc[2]
            fk=far[2] if far is not None else k
            evidence=max(abs(k),.82*abs(fk))
            if evidence>.22 and near is not None:
                self.bend=min(1.,self.bend+.24)
            elif evidence<.14:
                self.bend=max(0.,self.bend-.13)
            else:
                self.bend=max(0.,self.bend-.025)
        self.preview_arc=far if far is not None else self.arc
        for t in self.tracks:
            x=t['x']-ds*cos(.5*da)
            y=t['y']-ds*sin(.5*da)
            t['x']=x*cos(da)+y*sin(da)
            t['y']=y*cos(da)-x*sin(da)
            t['miss']+=1
        obj=self.cylinder(rgb)
        if obj is not None:
            x,y=obj
            match=None
            best=1.
            for t in self.tracks:
                score=((x-t['x'])/(.105+.10*x))**2+((y-t['y'])/(.065+.035*x))**2
                if score<best:
                    best=score
                    match=t
            if match is None:
                match={'x':x,'y':y,'n':0,'miss':0,'off':None,'quality':0}
                self.tracks.append(match)
            alpha=.55 if match['n'] else 1.
            match['x']+=alpha*(x-match['x'])
            match['y']+=alpha*(y-match['y'])
            match['n']+=1
            match['miss']=0
        self.tracks=[t for t in self.tracks if t is self.active or (t['x']>-.34 and t['miss']<(28 if t['n']>=2 else 3))]
        if self.arc is None:return
        for t in self.tracks:
            x,y=t['x'],t['y']
            d,a,k=self.arc
            u=x*cos(a)+y*sin(a)
            v=y*cos(a)-x*sin(a)-d
            t['dist']=u
            if abs(k)>.04 and 1.-k*v>.15:
                t['dist']=atan(k*u/(1.-k*v))/k
            if t['miss']>1 or x<.34:continue
            model=self.preview_arc if x>.67 else self.arc
            off=float(self.arc_distance(x,y,*model))
            if abs(off)>.34:continue
            if t['off'] is None:
                t['off']=off
            else:
                rate=.46 if x<.89 else .28
                t['off']+=rate*self.clip(off-t['off'],-.14,.14)
            t['quality']+=1

    def available_posts(self):
        return sorted([t for t in self.tracks if t is not self.active and t['n']>=2 and t['quality']>=2 and t['off'] is not None and abs(t['off'])<.265 and .17<t.get('dist',-1.)<1.65 and t['miss']<15],key=lambda t:t['dist'])

    def choose_post(self,t,keep):
        off=t['off']
        if keep and self.arc_side:
            limit=.034+.028*self.clip((1.05-t['dist'])/.45,0.,1.)
            if self.arc_side*off>limit:self.arc_side=-self.arc_side
        else:
            if abs(off)<.026:
                self.arc_side=-1 if self.arc[2]>0 else 1
            else:
                self.arc_side=-1 if off>0 else 1
        self.active=t
        self.arc_goal=self.arc_side*self.clip(.252+.78*self.arc_side*off,.135,.284)

    def drive_arc(self,normal):
        d,a,k=self.arc
        upcoming=self.available_posts()
        if self.active is not None:
            dist=self.active.get('dist',self.active['x'])
            release=.192
            if upcoming and upcoming[0]['dist']-dist<1.13:release=.16
            if dist< -release:
                old=self.active
                self.tracks=[t for t in self.tracks if t is not old]
                self.active=None
                if upcoming and upcoming[0]['dist']<1.42:
                    self.choose_post(upcoming[0],True)
        if self.active is None and upcoming and upcoming[0]['dist']<1.27:
            self.choose_post(upcoming[0],abs(d)>.09)
        if self.active is not None:
            t=self.active
            dist=t.get('dist',t['x'])
            off=t['off']
            if dist>.88 and self.arc_side*off>.075 and abs(d)<.105:
                self.arc_side=-self.arc_side
            toward=self.arc_side*off
            desired=self.arc_side*self.clip(.252+.78*toward,.135,.284)
            if dist>.28:
                self.arc_goal+=.42*(desired-self.arc_goal)
            goal=self.arc_goal
        else:
            dist=-1.
            self.arc_goal=0.
            goal=0.
            if abs(d)<.046 and abs(a)<.115:
                self.arc_mode=False
                self.arc_side=0
                self.side=0
                self.prev_angle=None
                self.confirm=0
                self.candidate=None
                self.line_widths.clear()
                self.line_half=None
                self.bias_k=self.arc_bias
                self.curvature=self.clip(k+12*d+5*a-self.arc_bias,-2.,2.)
                turn=.084*self.curvature
                return 7.*(1.+turn),7.*(1.-turn)
        error=d+goal
        crossing=self.clip((abs(error)-.22)/.16,0.,1.)*self.clip((1.03-dist)/.34,0.,1.) if dist>0 else 0.
        urgent=self.active is not None and 0.<dist<1.13 and abs(error)>.105
        kp=25.5+5.*crossing if urgent else 20.5
        ka=7.8+.65*crossing if urgent else 6.95
        if self.preview_arc is not None:
            fk=self.preview_arc[2]
            k+=.24*self.clip(fk-k,-.85,.85)
        feed=k/max(.55,1.-k*goal)
        command=feed+kp*error+ka*a-self.arc_bias
        if abs(d)>.266 and d*command<0:
            command+=self.clip((abs(d)-.266)*42.,0.,2.2)*(1. if d>0 else -1.)
        limit=3.85+1.25*crossing if urgent else 3.45
        if self.arc_loss>5:
            command=.6*command+.4*(self.curvature or 0.)
            limit=min(limit,3.)
        command=self.clip(command,-limit,limit)
        self.curvature=command
        speed=6.85 if abs(command)>3.2 else 7.
        turn=.084*command
        return speed*(1.+turn),speed*(1.-turn)

    def close_observations(self,rgb):
        # Recover the two tangent rays of a nearby vertical cylinder.
        f=self.guard_f
        c,s=cos(.23),sin(.23)
        im=rgb[43:117].astype(np.int16)
        grad=np.max(np.abs(np.diff(im[1:8],axis=1)),axis=2)
        strength=np.median(grad,axis=0)
        cuts=np.flatnonzero(((grad>5).sum(axis=0)>=5)&(strength>=7))+1
        if len(cuts)<2:return []
        if len(cuts)>24:
            cuts=np.sort(cuts[np.argsort(strength[cuts-1])[-24:]])
        scale=f*c-(47.-59.5)*s
        candidates=[]
        for j,l in enumerate(cuts):
            for r in cuts[j+1:]:
                w=r-l
                if w<19 or w>115:continue
                al=atan((l-80.)/scale)
                ar=atan((r-80.)/scale)
                angle=.5*(al+ar)
                radius=.072/sin(.5*(ar-al))
                z=radius*cos(angle)
                y=radius*sin(angle)
                if not .125<z<.62 or abs(y)>.39:continue
                face=z-.072*cos(angle)
                base=59.5+f*(.127*c-face*s)/(face*c+.127*s)
                if base<57 or base>113:continue
                centre=80+tan(angle)*(f*c-(base-59.5)*s)
                col=int(round(centre))
                if col<5 or col>154:continue
                # The bottom of the silhouette must agree with its width.
                lo=max(9,int(base-43)-4)
                hi=min(len(im)-1,int(base-43)+5)
                if hi<=lo:continue
                part=im[lo:hi+1,col-3:col+4]
                jumps=np.median(np.max(np.abs(np.diff(part,axis=0)),axis=2),axis=1)
                q=int(np.argmax(jumps))
                contrast=float(jumps[q])
                if contrast<7:continue
                observed=43.5+lo+q
                mismatch=abs(observed-base)
                if mismatch>3.7:continue
                inner=im[1:8,l+2:r-2]
                if np.median(np.max(np.ptp(inner,axis=0),axis=1))>13:continue
                # Check the footprint at several lateral positions.
                support=0
                for frac in (-.20,.20):
                    cc=int(round(centre+frac*w))
                    if not 3<=cc<=156:continue
                    strip=im[lo:hi+1,cc-2:cc+3]
                    b=np.median(np.max(np.abs(np.diff(strip,axis=0)),axis=2),axis=1)
                    if b.max()>=6 and abs(int(np.argmax(b))-q)<=4:support+=1
                if support<1:continue
                zb=.127*(f*c-(observed-59.5)*s)/(f*s+(observed-59.5)*c)+.072*cos(angle)
                depth=.78*z+.22*zb
                quality=min(55.,float(strength[l-1]))+min(55.,float(strength[r-1]))+min(35.,contrast)+14*support-6*mismatch
                candidates.append((quality,int(l),int(r),.112+depth,depth*tan(angle)))
        accepted=[]
        for score,l,r,x,y in sorted(candidates,reverse=True):
            if any(min(r,b)-max(l,a)>.35*min(r-l,b-a) for a,b,_,_ in accepted):continue
            accepted.append((l,r,x,y))
            if len(accepted)>=3:break
        return [(x,y) for _,_,x,y in accepted]

    def weak_observations(self,rgb,primary):
        # Accumulate edge evidence along projected vertical lines. The
        # image columns of an upright edge vary with camera pitch.
        f=self.guard_f
        c,s=cos(.23),sin(.23)
        im=rgb[43:117].astype(np.int16)
        gx=np.max(np.abs(np.diff(im,axis=1)),axis=2)
        gy=np.max(np.abs(np.diff(im,axis=0)),axis=2)
        scale=f*c-(47.-59.5)*s
        levels=np.arange(2,16)
        factor=(f*c-(levels+43.-59.5)*s)/scale
        cols=np.arange(2,159)
        projected=np.rint(80.+factor[:,None]*(cols[None,:]-80.)).astype(int)-1
        projected=np.clip(projected,1,157)
        idx=levels[:,None]
        evidence=gx[idx,projected].astype(float)
        nearby=np.maximum(gx[idx,projected-1],gx[idx,projected+1])
        evidence=np.maximum(evidence,.70*nearby)
        score=np.minimum(evidence,35.).sum(axis=0)
        valid=((evidence>=3.).sum(axis=0)>=10)&(score>=58.)
        order=np.argsort(-score)
        cuts=[]
        for j in order:
            if not valid[j]:continue
            col=int(cols[j])
            if any(abs(col-u)<3 for u in cuts):continue
            cuts.append(col)
            if len(cuts)>=16:break
        cuts.sort()
        found=[]
        for j,l in enumerate(cuts):
            for r in cuts[j+1:]:
                w=r-l
                if w<21 or w>113:continue
                al=atan((l-80.)/scale)
                ar=atan((r-80.)/scale)
                angle=.5*(al+ar)
                radius=.072/sin(.5*(ar-al))
                z=radius*cos(angle)
                y=radius*sin(angle)
                if not .145<z<.55 or abs(y)>.33:continue
                if any(abs(x-.112-z)<.085 and abs(v-y)<.055 for x,v in primary):continue
                face=z-.072*cos(angle)
                base=59.5+f*(.127*c-face*s)/(face*c+.127*s)
                if not 61.<base<112.:continue
                # A ground marking cannot normally maintain both vertical
                # tangents from the horizon to just above the footprint.
                bottom=int(base)-43
                levels2=np.arange(5,max(10,bottom-5),2)
                fac=(f*c-(levels2+43.-59.5)*s)/scale
                quality=0.
                valid_pair=True
                for col in (l,r):
                    pos=np.rint(80.+fac*(col-80.)).astype(int)-1
                    pos=np.clip(pos,2,156)
                    edge=np.maximum.reduce([gx[levels2,pos+h] for h in (-2,-1,0,1,2)])
                    if np.count_nonzero(edge>=4)<.73*len(edge):
                        valid_pair=False
                        break
                    quality+=float(np.median(np.minimum(edge,45)))
                if not valid_pair:continue
                centre=80.+tan(angle)*(f*c-(base-59.5)*s)
                lo=max(12,bottom-4)
                hi=min(len(gy),bottom+5)
                heights=[]
                strengths=[]
                for frac in (-.19,0.,.19):
                    cc=int(round(centre+frac*w))
                    if cc<3 or cc>156:continue
                    strip=np.median(gy[lo:hi,cc-2:cc+3],axis=1)
                    q=int(np.argmax(strip))
                    if strip[q]<4:continue
                    heights.append(43.5+lo+q)
                    strengths.append(float(strip[q]))
                if len(heights)<3 or max(heights)-min(heights)>3.5:continue
                observed=float(np.median(heights))
                if abs(observed-base)>3.:continue
                inner=im[2:12,l+3:r-3]
                if np.median(np.max(np.ptp(inner,axis=0),axis=1))>15:continue
                zb=.127*(f*c-(observed-59.5)*s)/(f*s+(observed-59.5)*c)+.072*cos(angle)
                depth=.55*z+.45*zb
                quality+=min(40.,min(strengths))-8.*abs(observed-base)
                found.append((quality,l,r,.112+depth,depth*tan(angle)))
        accepted=[]
        for q,l,r,x,y in sorted(found,reverse=True):
            if any(min(r,b)-max(l,a)>.30*min(r-l,b-a) for a,b,_,_ in accepted):continue
            accepted.append((l,r,x,y))
            if len(accepted)>=2:break
        return [(x,y) for _,_,x,y in accepted]

    def guard_update(self,rgb):
        l,r=self.last_wheels
        bias=self.arc_bias if self.arc_mode else self.bias_k
        bias=self.clip(bias,-.60,.60)
        ds=.0045*.5*(l*(1.+.168*bias)+r)
        da=.0045*((l-r)/.168+l*bias)
        c,s=cos(da),sin(da)
        for t in self.guard_tracks:
            x=t['x']-ds*cos(.5*da)
            y=t['y']-ds*sin(.5*da)
            t['x']=c*x+s*y
            t['y']=c*y-s*x
            t['miss']+=1
            t['blind']+=abs(ds)
        primary=self.close_observations(rgb)
        secondary=self.weak_observations(rgb,primary)
        observations=[(x,y,True) for x,y in primary]+[(x,y,False) for x,y in secondary]
        for x,y,strong in observations:
            best=None
            cost=1.
            for t in self.guard_tracks:
                if not t['miss']:continue
                e=((x-t['x'])/.065)**2+((y-t['y'])/.041)**2
                if e<cost:
                    best=t
                    cost=e
            if best is None:
                best={'x':x,'y':y,'n':0,'miss':0,'blind':0.,'strong':0,'weak':0,'err':0.}
                self.guard_tracks.append(best)
            if best['n']:
                best['err']=.65*best['err']+.35*cost
            gain=.54 if best['n'] else 1.
            if not strong and best['strong']>=2:
                gain=.22
            best['x']+=gain*(x-best['x'])
            best['y']+=gain*(y-best['y'])
            best['n']+=1
            best['strong']+=int(strong)
            best['weak']+=int(not strong)
            best['miss']=0
            best['blind']=0.
        self.guard_tracks=[t for t in self.guard_tracks if t['x']>-.18 and t['blind']<(.49 if t['n']>=3 else .085)]
        if self.guard_target is not None and not any(t is self.guard_target for t in self.guard_tracks):
            self.guard_target=None
            self.guard_side=0

    @staticmethod
    def swept_clearance(x,y,k,road,decay):
        # Integrate forward in short spatial increments, including the corners.
        best=1.
        lateral=y
        advance=0.
        for j in range(32):
            dx=max(0.,abs(x)-.1035)
            dy=max(0.,abs(y)-.098)
            gap=(dx*dx+dy*dy)**.5-.072
            if gap<best:
                best=gap
                lateral=y
            if x<-.145:break
            turn=k
            if decay:
                mix=min(1.,max(0.,(advance-.045)/.14))
                turn=k+(road-k)*mix
            da=.018*turn
            c,s=cos(da),sin(da)
            u=x-.018*cos(.5*da)
            v=y-.018*sin(.5*da)
            x,y=c*u+s*v,c*v-s*u
            advance+=.018
        return best,lateral

    def guard_drive(self,rgb,wheels):
        self.guard_update(rgb)
        l,r=wheels
        speed=.5*(l+r)
        if speed<1.:return wheels
        bias=self.clip(self.arc_bias if self.arc_mode else self.bias_k,-.60,.60)
        k=(l-r)/(.168*speed)+bias*l/speed
        road=0.
        if self.arc is not None and self.arc_loss<4:
            d,a,cur=self.arc
            road=self.clip(cur/max(.62,1.+cur*d),-1.9,1.9)
        target=None
        risk=1.
        sign=0
        for t in self.guard_tracks:
            x,y=t['x'],t['y']
            locked=t is self.guard_target
            reliable=t['strong']>=3
            corroborated=t['n']>=4 and t['err']<.38
            if not (reliable or corroborated or locked):continue
            if not .035<x<(.48 if locked else .525):continue
            if abs(y)>.33:continue
            extended=t['blind']>.24
            if extended and not locked:
                if t['n']<5 or t['err']>.27 or t['blind']>.345 or x>.235:continue
            g1,y1=self.swept_clearance(x,y,k,road,False)
            g2,y2=self.swept_clearance(x,y,k,road,True)
            gap=max(g1,g2)
            early=x>=.435 and not locked
            if early:
                # Start farther away only when continuation and recovery
                # both predict deep intrusion and the road model agrees.
                if t['n']<4 or t['blind']>.075 or t['err']>.28:continue
                if gap>=-.038 or abs(k-road)>1.25:continue
                if self.arc is None or self.arc_loss>=3:continue
                g3,_=self.swept_clearance(x,y,road,road,False)
                if g3>=-.026:continue
            elif locked:
                if gap>=.022:continue
            elif extended or not reliable:
                if gap>=-.006:continue
            elif gap>=(.009 if x<.285 and t['n']>=5 and t['err']<.24 else .004):continue
            if gap>=risk:continue
            if locked:
                direction=self.guard_side
            elif abs(y2)>.045:
                direction=-1 if y2>0 else 1
            elif self.arc_mode and self.arc_side:
                direction=self.arc_side
            elif self.side:
                direction=self.side
            else:
                direction=-1 if y>0 else 1
            # Prefer the open side when a nearly head-on obstacle leaves
            # both steering directions plausible.
            if self.arc is not None and self.arc_loss<3:
                d,a,cur=self.arc
                outward=direction*(-d-.13*sin(a))
                if not locked and abs(y2)<.045 and outward>.145:
                    direction=-direction
                    outward=-outward
                if outward>.293 and not locked:continue
                if early and outward>.155:continue
            target=t
            sign=direction
            risk=gap
        if target is None:
            if self.guard_target is not None and self.guard_target['x']<.035:
                self.guard_target=None
                self.guard_side=0
            return wheels
        self.guard_target=target
        self.guard_side=sign
        x,y=target['x'],target['y']
        # Find the smallest additional turn that clears both predicted sweeps.
        needed=sign*k
        best_gap=risk
        for add in (.45,.9,1.4,2.,2.7,3.5,4.4,5.4,6.6,8.):
            trial=min(5.25,sign*k+add)
            if trial<=needed:continue
            g1,_=self.swept_clearance(x,y,sign*trial,road,False)
            g2,_=self.swept_clearance(x,y,sign*trial,road,True)
            score=min(g1,g2)
            if score>best_gap+.0002:
                needed=trial
                best_gap=score
            if best_gap>.029 or trial>=5.25:break
        if needed<=sign*k+.01:return wheels
        cmd=self.clip((sign*needed-bias)/(1.+.084*bias),-5.35,5.35)
        speed=min(speed,6.8,10.95/(1.+.084*abs(cmd)))
        if self.side and not self.arc_mode:
            self.prev_k=cmd
        self.curvature=cmd
        return speed*(1.+.084*cmd),speed*(1.-.084*cmd)

    def step(self,rgb):
        normal=self.follow(rgb)
        self.map_update(rgb)
        if not self.arc_mode and self.arc is not None and self.bend>=.58 and self.arc_loss<3:
            posts=self.available_posts()
            if posts and posts[0]['dist']<1.32:
                self.arc_mode=True
                self.arc_side=self.side
                self.choose_post(posts[0],bool(self.side) and abs(self.arc[0])>.105)
                self.side=0
                self.confirm=0
                self.candidate=None
                self.pending=None
                self.next_post=None
                self.prev_angle=None
        if self.arc_mode and self.arc is not None:
            wheels=self.drive_arc(normal)
        else:
            wheels=self.original_step(rgb,normal)
        wheels=self.guard_drive(rgb,wheels)
        self.last_wheels=tuple(self.clip(v,-11.,11.) if np.isfinite(v) else 0. for v in wheels)
        return self.last_wheels

    def original_step(self,rgb,normal):
        left,right=normal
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
