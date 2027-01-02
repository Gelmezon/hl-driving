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
        self.previous_obj=None
        self.next_obj=None
        self.next_candidate=None
        self.next_count=0
        self.lane_state=None
        self.last_speed=0.
        self.last_turn=0.
        self.missing=0
        self.trim=0.
        self.turn_bias=0.
        self.switching=False
        self.curvature = None
        self.ground = None
        self.half = .451
        self.width_history = deque(maxlen=60)
        self.arc_pose=None
        self.arc_cloud=[]
        self.arc_motion=(0.,0.)
        self.arc_bias=0.
        self.arc_quality=0
        self.arc_bend=0
        self.arc_active=False
        self.arc_candidate=None
        self.arc_count=0
        self.arc_wait=None
        self.arc_shift=0.
        self.arc_side=0
        self.arc_dist=0.
        self.arc_lost=0
        self.arc_offset=0.
        self.arc_switch=False
        self.arc_last_k=0.
        self.arc_front=None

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
                if w<7 or w>25 or abs((r+l)/2-80)>49:
                    continue
                block=a[:,l+1:r-1]
                if np.median(np.max(np.ptp(block[1:7],axis=0),axis=-1))>10:
                    continue
                v=np.max(np.abs(np.diff(block,axis=0)),axis=2)
                base=np.median(v,axis=1)
                lo,hi=max(5,round(.84*w)-2),min(len(base),round(.98*w)+3)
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
        z=.55*10.6/w+.45*(9.6/height+.025)
        x=.112+z
        y=z*pixels*.01358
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
            delta=x[:,None]-x[None,:]
            pairs=np.abs(delta)>.075
            if not pairs.any():continue
            slope=float(np.median((y[:,None]-y[None,:])[pairs]/delta[pairs]))
            intercept=float(np.median(y-slope*x))
            keep=np.abs(y-slope*x-intercept)<.028
            if keep.sum()<3:continue
            x,y=x[keep],y[keep]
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
                    quality=len(x)+min(8.,12.*float(np.ptp(x)))+(6 if sign==side else 0)
                    if self.lane_state is not None:
                        pred,heading=self.lane_state
                        discrepancy=abs(d/(1+m*m)**.5-pred)+.32*abs(m-heading)
                        if discrepancy>.19:continue
                        quality-=55.*discrepancy
                    models.append((quality,d,m))
        if not models:return None
        _,d,m=max(models)
        return d,m

    def preview_post(self,rgb,ds,lateral,m):
        norm=(1+m*m)**.5
        advance=ds/norm
        if self.next_obj is not None:
            distance,offset=self.next_obj
            self.next_obj=(distance-advance,offset)
        if self.next_candidate is not None:
            distance,offset=self.next_candidate
            self.next_candidate=(distance-advance,offset)
        if self.travel>.64 or self.missing>2:
            return
        obj=self.cylinder(rgb)
        if obj is None:
            self.next_count=max(0,self.next_count-1)
            return
        x,y=obj
        distance=(x+m*y)/norm
        offset=(y-m*x)/norm-lateral
        if abs(offset)>.245 or distance<.38 or distance-self.travel<.40:
            self.next_count=max(0,self.next_count-1)
            return
        if self.next_obj is not None:
            old_distance,old_offset=self.next_obj
            if abs(distance-old_distance)<.21 and abs(offset-old_offset)<.085:
                self.next_obj=(.65*old_distance+.35*distance,.7*old_offset+.3*offset)
                self.next_candidate=None
                self.next_count=0
                return
            if distance>old_distance-.26:
                return
        if self.next_candidate is not None:
            old_distance,old_offset=self.next_candidate
            if abs(distance-old_distance)<.20 and abs(offset-old_offset)<.075:
                distance=.55*distance+.45*old_distance
                offset=.55*offset+.45*old_offset
                self.next_count+=1
            else:
                self.next_count=1
        else:
            self.next_count=1
        self.next_candidate=(distance,offset)
        if self.next_count>=2:
            self.next_obj=self.next_candidate
            self.next_candidate=None
            self.next_count=0

    @staticmethod
    def arc_clip(x,a,b):
        return max(a,min(b,float(x)))

    def arc_points(self,rgb):
        rr=np.arange(51,109,2)
        f=80/tan(.84)
        s,c=sin(.23),cos(.23)
        scale=.127/(f*s+(rr-59.5)*c)
        xx=.112+scale*(f*c-(rr-59.5)*s)
        img=rgb[rr].astype(np.int16)
        near=np.max(np.abs(img-self.ground),axis=2)<12
        jump=np.max(np.abs(np.diff(img,axis=1)),axis=2)>6
        light=np.diff(img.mean(axis=2),axis=1)
        parts=[]
        for sign in (-1,1):
            if sign<0:
                mask=near[:,:-1]&(~near[:,1:])&jump
                ridge=near[:,:-1]&(light>24)
            else:
                mask=near[:,1:]&(~near[:,:-1])&jump
                ridge=near[:,1:]&(light< -24)
            mask=mask|ridge
            valid=mask.any(axis=1)
            if sign<0:
                cuts=1+np.argmax(mask,axis=1)
            else:
                cuts=159-np.argmax(mask[:,::-1],axis=1)
            y=(cuts-80)*scale
            valid &= (cuts>1)&(cuts<159)&(xx<1.28)
            if self.arc_pose is not None:
                d,a,k=self.arc_pose
                u=xx*cos(a)+y*sin(a)
                v=y*cos(a)-xx*sin(a)-d
                err=v-.5*k*(u*u+v*v-self.half*self.half)-sign*self.half
                valid &= np.abs(err)<(.17+.21*xx*xx)
            else:
                valid &= sign*y>-.23
            if valid.any():
                parts.append(np.column_stack((xx[valid],y[valid],np.full(int(valid.sum()),sign),np.ones(int(valid.sum())))))
        if not parts:return np.empty((0,4))
        return np.vstack(parts)

    def arc_fit(self,points,prior,front=False):
        if len(points)<5:return None
        x,y,side,age=points.T
        d,a,k=prior
        if front:
            weight=age*np.clip(1.35-x,.22,1.)
        else:
            weight=age/(1.+(np.maximum(x,0.)/.61)**4)
        if np.ptp(x)<.135:return None
        for iteration in range(5):
            ca,sa=cos(a),sin(a)
            u=x*ca+y*sa
            v=y*ca-x*sa-d
            q=.5*(u*u+v*v-self.half*self.half)
            residual=v-k*q-side*self.half
            tolerance=.055 if iteration==0 else .023
            robust=np.minimum(1.,tolerance/(np.abs(residual)+1e-7))**2
            w=weight*robust
            total=float(w.sum())
            if total<1.2:return None
            w=w/total
            jac=np.column_stack((k*v-1.,-u*(1.+k*d),-q))
            if self.arc_quality<2:
                reg=np.array([.0015,.0006,.00012])
            elif front:
                reg=np.array([.012,.002,.00014])
            else:
                reg=np.array([.017,.0021,.00024])
            matrix=jac.T@(w[:,None]*jac)+np.diag(reg)
            rhs=-(jac.T@(w*residual))-reg*(np.array([d,a,k])-prior)
            try:
                delta=np.linalg.solve(matrix,rhs)
            except np.linalg.LinAlgError:
                return None
            d=self.arc_clip(d+self.arc_clip(delta[0],-.13,.13),-.52,.52)
            a=self.arc_clip(a+self.arc_clip(delta[1],-.26,.26),-.97,.97)
            k=self.arc_clip(k+self.arc_clip(delta[2],-.65,.65),-1.65,1.65)
        u=x*cos(a)+y*sin(a)
        v=y*cos(a)-x*sin(a)-d
        err=np.abs(v-.5*k*(u*u+v*v-self.half*self.half)-side*self.half)
        good=err<.036
        if good.sum()<5 or np.ptp(x[good])<.14:return None
        if float(weight[good].sum())<.43*float(weight.sum()):return None
        return float(d),float(a),float(k)

    def arc_observe(self,rgb):
        ds,turn=self.arc_motion
        rotation=turn+self.arc_bias*ds
        advance=ds
        if self.arc_pose is not None:
            d,a,k=self.arc_pose
            advance=ds*cos(a)/max(.61,1.+k*d)
            da=k*advance-rotation
            d+=ds*sin(a+.5*da)
            a=self.arc_clip(a+da,-.97,.97)
            self.arc_pose=(d,a,k)
        ca,sa=cos(rotation),sin(rotation)
        dx=ds*cos(.5*rotation)
        dy=ds*sin(.5*rotation)
        updated=[]
        for cloud,travel in self.arc_cloud:
            travel+=ds
            if travel>.64:continue
            x=cloud[:,0]-dx
            y=cloud[:,1]-dy
            moved=np.column_stack((ca*x+sa*y,ca*y-sa*x,cloud[:,2],cloud[:,3]*.915))
            moved=moved[(moved[:,0]>-.20)&(moved[:,0]<.84)]
            if len(moved):updated.append((moved,travel))
        self.arc_cloud=updated[-21:]
        current=self.arc_points(rgb)
        prior=self.arc_pose if self.arc_pose is not None else (0.,0.,0.)
        if len(current):
            fresh=current.copy()
            fresh[:,3]=2.4
            all_points=np.vstack([fresh]+[item[0] for item in self.arc_cloud])
        elif self.arc_cloud:
            all_points=np.vstack([item[0] for item in self.arc_cloud])
        else:
            all_points=np.empty((0,4))
        fit=self.arc_fit(all_points,prior) if len(current)>=3 else None
        if fit is not None:
            d,a,k=fit
            if self.arc_quality>=4 and ds>.018 and abs(a-prior[1])<.09 and abs(d-prior[0])<.045:
                self.arc_bias=self.arc_clip(.992*self.arc_bias-1.18*(a-prior[1]),-.61,.61)
            if self.arc_quality>=2:
                d=prior[0]+.84*(d-prior[0])
                a=prior[1]+.82*(a-prior[1])
                k=prior[2]+.67*(k-prior[2])
            self.arc_pose=(d,a,k)
            self.arc_quality=min(12,self.arc_quality+1)
            self.arc_lost=0
        else:
            self.arc_lost+=1
            self.arc_quality=max(0,self.arc_quality-1)
        if len(current):
            self.arc_cloud.append((current,0.))
        if self.arc_pose is not None:
            self.arc_front=self.arc_fit(current,self.arc_pose,True)
            d,a,k=self.arc_pose
            fk=self.arc_front[2] if self.arc_front is not None else k
            if self.arc_quality>=3 and (abs(k)>.19 or (abs(fk)>.26 and abs(k)>.095)):
                self.arc_bend=min(10,self.arc_bend+2)
            else:
                self.arc_bend=max(0,self.arc_bend-1)
        if self.arc_lost>9 and not self.arc_active:
            self.arc_pose=None
            self.arc_cloud=[]
            self.arc_bend=0
        return advance

    def arc_object(self,rgb):
        if self.arc_pose is None or self.arc_lost>3:return None
        obj=self.cylinder(rgb)
        if obj is None:return None
        x,y=obj
        z=max(.18,x-.112)
        slope=y/z
        correction=1.+.26*slope*slope
        x=.112+z*correction
        y*=correction
        d,a,k=self.arc_pose
        if self.arc_front is not None:
            fd,fa,fk=self.arc_front
            if abs(fd-d)<.115 and abs(fa-a)<.26:
                blend=self.arc_clip((x-.32)/.55,.25,.88)
                d+=blend*(fd-d)
                a+=blend*(fa-a)
                k+=blend*(fk-k)
        u=x*cos(a)+y*sin(a)
        v=y*cos(a)-x*sin(a)-d
        if abs(k)>.025:
            radius=((1.-k*v)**2+(k*u)**2)**.5
            offset=(2.*v-k*(u*u+v*v))/(1.+radius)
            distance=float(np.arctan2(k*u,1.-k*v))/k
        else:
            offset=v-.5*k*u*u
            distance=u
        if not (.33<distance<1.85 and abs(offset)<.275):return None
        return distance,offset

    def arc_confirm(self,obj,advance):
        if self.arc_candidate is not None:
            s,e=self.arc_candidate
            self.arc_candidate=(s-advance,e)
        if obj is None:
            self.arc_count=max(0,self.arc_count-1)
            if not self.arc_count:self.arc_candidate=None
            return None
        s,e=obj
        if self.arc_candidate is not None:
            old,off=self.arc_candidate
            if abs(s-old)<.24 and abs(e-off)<.105:
                self.arc_count+=1
                s=.54*s+.46*old
                e=.55*e+.45*off
            else:
                self.arc_count=1
        else:
            self.arc_count=1
        self.arc_candidate=(s,e)
        if self.arc_count>=2:return s,e
        return None

    def arc_choose(self,distance,offset,previous):
        d,a,k=self.arc_pose
        if previous and previous*offset<.064:
            side=previous
        elif abs(offset)>.025:
            side=-1 if offset>0 else 1
        else:
            tendency=-d-.24*sin(a)
            side=1 if tendency>=0 else -1
            if abs(tendency)<.025 and abs(k)>.25:
                side=1 if k>0 else -1
        self.arc_switch=bool(previous and side!=previous and distance<1.25)
        self.arc_side=side
        self.arc_dist=distance
        self.arc_offset=offset
        self.arc_goal()
        self.arc_wait=None
        self.arc_candidate=None
        self.arc_count=0

    def arc_goal(self):
        rel=self.arc_side*self.arc_offset
        shift=.249+(.87 if rel<0 else .56)*rel
        self.arc_shift=self.arc_side*self.arc_clip(shift,.107,.273)

    def arc_drive(self,advance,observed,normal):
        d,a,k=self.arc_pose
        self.arc_dist-=advance
        if self.arc_wait is not None:
            s,e=self.arc_wait
            self.arc_wait=(s-advance,e)
        if observed is not None:
            s,e=observed
            if self.arc_dist>.32 and abs(s-self.arc_dist)<.22 and abs(e-self.arc_offset)<.115:
                self.arc_dist+=.32*(s-self.arc_dist)
                self.arc_offset+=.34*(e-self.arc_offset)
                self.arc_goal()
            elif s-self.arc_dist>.41 and self.arc_dist<.77:
                if self.arc_wait is None:
                    self.arc_wait=(s,e)
                else:
                    old,off=self.arc_wait
                    if abs(s-old)<.23 and abs(e-off)<.12:
                        self.arc_wait=(.58*old+.42*s,.57*off+.43*e)
                    elif s<old-.24:
                        self.arc_wait=(s,e)
        if self.arc_dist<-.165 and self.arc_wait is not None:
            s,e=self.arc_wait
            if s>.25:
                self.arc_choose(s,e,self.arc_side)
            else:
                self.arc_wait=None
        if self.arc_dist<-.62 and abs(d)<.048 and abs(a)<.13 and self.arc_wait is None:
            self.arc_active=False
            self.arc_count=0
            self.arc_candidate=None
            self.side=0
            self.lane_state=None
            self.previous_obj=None
            self.next_obj=None
            self.next_candidate=None
            self.next_count=0
            self.confirm=0
            return normal
        if self.arc_dist< -1.25 and self.arc_wait is None:
            self.arc_active=False
            self.side=0
            self.lane_state=None
            self.confirm=0
            self.previous_obj=None
            self.next_obj=None
            self.next_candidate=None
            self.next_count=0
            return normal
        goal=self.arc_shift
        if self.arc_dist<-.205:
            t=self.arc_clip((-self.arc_dist-.205)/.34,0.,1.)
            goal*=1.-t*t*(3.-2.*t)
        error=d+goal
        if self.arc_switch and (self.arc_dist<-.12 or (abs(error)<.042 and abs(a)<.12)):
            self.arc_switch=False
        kp,kd=(32.,9.6) if self.arc_switch else (23.,8.05)
        feed=k
        if self.arc_front is not None and abs(self.arc_front[2]-k)<.85:
            feed+=.24*(self.arc_front[2]-k)
        feed=feed/max(.63,1.-feed*goal)
        command=feed+kp*error+kd*sin(a)-.88*self.arc_bias
        if self.arc_lost>=3:
            command=.65*command+.35*self.arc_last_k
        for sign in (-1,1):
            outward=-sign*d
            heading=-sign*sin(a)
            predicted=outward+.112*max(0.,heading)+max(0.,heading)**2/5.6
            if heading>0 and predicted>.277:
                cap=sign*feed-1.05-19.*(predicted-.277)-2.2*heading
                command=sign*min(sign*command,cap)
            elif outward>.268 and heading>-.055:
                cap=sign*feed-7.5*heading-18.*(outward-.268)
                command=sign*min(sign*command,cap)
        limit=3.65 if self.arc_switch else 3.22
        command=self.arc_clip(command,-limit,limit)
        self.arc_last_k=command
        self.curvature=command/1.09
        speed=7.45 if abs(command)<1.65 else 6.55
        if self.arc_switch or abs(a)>.42:speed=min(speed,6.15)
        if self.arc_lost>2:speed=min(speed,5.85)
        turn=.084*command
        return speed*(1.+turn),speed*(1.-turn)

    def step(self,rgb):
        if self.arc_active:
            normal=self.follow(rgb)
        else:
            normal=self.legacy_step(rgb)
        advance=self.arc_observe(rgb)
        result=normal
        if self.arc_pose is not None and (self.arc_active or self.arc_bend>=3):
            obj=self.arc_object(rgb)
            seen=self.arc_confirm(obj,advance)
            if self.arc_active:
                result=self.arc_drive(advance,seen,normal)
            elif seen is not None and self.arc_quality>=3:
                distance,offset=seen
                compatible=(self.side==0 or abs(self.travel-distance)<.29 or self.travel<-.17)
                if compatible and distance>.38 and abs(offset)<.235:
                    self.arc_active=True
                    previous=self.side if self.side and self.travel<-.17 else 0
                    self.arc_choose(distance,offset,previous)
                    self.arc_last_k=self.curvature or 0.
                    self.side=0
                    self.lane_state=None
                    self.confirm=0
                    self.previous_obj=None
                    self.next_obj=None
                    self.next_candidate=None
                    self.next_count=0
                    result=self.arc_drive(0.,None,normal)
        else:
            self.arc_candidate=None
            self.arc_count=0
        left=self.arc_clip(result[0],-11.,11.)
        right=self.arc_clip(result[1],-11.,11.)
        self.arc_motion=(.00225*(left+right),.0045*(left-right)/.168)
        return left,right

    def legacy_step(self,rgb):
        left,right=self.follow(rgb)
        if self.done:
            return left,right
        if self.side==0:
            obj=self.cylinder(rgb)
            if obj is None:
                self.confirm=0
                self.previous_obj=None
                return left,right
            x,y=obj
            line=self.road_line(rgb,0)
            if line is None:
                return left,right
            d,m=line
            offset=(y-d-m*x)/(1+m*m)**.5
            norm=(1+m*m)**.5
            distance=(x+m*y)/norm
            if abs(offset)>.27 or distance<.40:
                self.confirm=0
                self.previous_obj=None
                return left,right
            if self.previous_obj is not None:
                old_distance,old_offset=self.previous_obj
                if abs(distance-old_distance+.035)>.23 or abs(offset-old_offset)>.085:
                    self.confirm=0
                else:
                    offset=.55*offset+.45*old_offset
                    distance=.55*distance+.45*(old_distance-.035)
            self.previous_obj=(distance,offset)
            self.confirm+=1
            if self.confirm<2:
                return left,right
            lateral=d/norm
            if abs(offset)>.018:
                self.side=-1 if offset>0 else 1
            else:
                self.side=1 if lateral-.20*m<0 else -1
            clearance=.258+.82*self.side*offset
            self.shift=self.side*max(.112,min(.272,clearance))
            self.travel=distance
            self.lane_state=(lateral,m)
            self.last_speed=0.
            self.last_turn=0.
            self.missing=0
            self.trim=0.
            self.turn_bias=0.
            self.switching=False
        ds=.0045*self.last_speed
        lateral,m=self.lane_state
        angle=float(np.arctan(m))
        delta=ds*(self.last_turn-self.turn_bias)
        middle=angle-.5*delta
        lateral+=ds*sin(middle)
        m=tan(max(-1.03,min(1.03,angle-delta)))
        self.travel-=ds*cos(middle)
        self.lane_state=(lateral,m)
        line=self.road_line(rgb,self.side)
        if line is not None:
            d,measured=line
            observed=d/(1+measured*measured)**.5
            if ds>.02 and self.missing==0 and abs(measured-m)<.095 and abs(observed-lateral)<.045 and abs(self.last_turn)<2.1:
                innovation=float(np.arctan(measured)-np.arctan(m))
                self.turn_bias=max(-.65,min(.65,self.turn_bias+1.65*innovation))
            lateral+=.62*(observed-lateral)
            m+=.58*(measured-m)
            self.missing=0
        else:
            self.missing+=1
        self.lane_state=(lateral,m)
        self.preview_post(rgb,ds,lateral,m)
        if self.next_obj is not None and self.travel<-.18:
            distance,offset=self.next_obj
            if distance>.22:
                side=self.side
                inward=side*offset
                keep_limit=.069+.012*max(0.,min(1.,(1.02-distance)/.38))
                if inward>keep_limit:
                    side=-side
                self.switching=side!=self.side and distance<1.12
                relative=side*offset
                if relative>0.:
                    clearance=.252+.43*relative
                else:
                    clearance=.254+.84*relative
                self.shift=side*max(.11,min(.282,clearance))
                self.side=side
                self.travel=distance
                self.trim*=.35
            self.next_obj=None
            self.next_candidate=None
            self.next_count=0
        if self.travel<-.98 or (self.travel<-.62 and abs(lateral)<.045 and abs(m)<.12):
            self.side=0
            self.confirm=0
            self.previous_obj=None
            self.next_obj=None
            self.next_candidate=None
            self.next_count=0
            self.lane_state=None
            self.trim=0.
            return left,right
        goal=self.shift
        if self.travel<-.255:
            goal*=max(0.,1.+(self.travel+.255)/.22)
        error=lateral+goal
        if self.travel>-.255 and self.missing==0 and abs(error)<.075 and abs(m)<.14:
            self.trim=max(-.32,min(.32,.985*self.trim+8.*ds*error))
        elif self.travel<-.255:
            self.trim*=.88
        if self.switching and (self.travel<-.14 or (abs(error)<.035 and abs(m)<.10)):
            self.switching=False
        if self.switching:
            k=31.*error+9.4*m+self.trim
        else:
            k=20.*error+7.3*m+self.trim
        k+=.84*self.turn_bias
        if self.missing>5 and self.travel<-.35:
            k=.55*k+.45*self.curvature
        outward=-self.side*lateral
        heading=-self.side*m
        if heading>0:
            h_angle=float(np.arctan(heading))
            projected=outward+.052*sin(h_angle)+(1.-cos(h_angle))/2.45
            if projected>.282:
                brake=-min(3.45,1.15+22.*(projected-.282)+2.4*h_angle)
                k=self.side*min(self.side*k,brake)
            elif outward>.265:
                limit=-7.5*heading-15.*(outward-.265)
                k=self.side*min(self.side*k,limit)
            if self.switching and h_angle>.52:
                k=self.side*min(self.side*k,1.1-12.*(h_angle-.52))
        limit=3.45 if self.switching else 2.8
        self.curvature=max(-limit,min(limit,k))
        turn=self.curvature*.084*1.09
        speed=7.6 if abs(self.curvature)<1.6 else 6.8
        if self.switching and abs(self.curvature)>2.2:
            speed=6.1
        if self.missing>3:
            speed=min(speed,6.2)
        self.last_speed=speed
        self.last_turn=self.curvature*1.09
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
