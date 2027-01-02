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
        self.bending=False
        self.road_k=0.
        self.fit_k=0.
        self.fit_good=False
        self.post_offset=0.
        self.extra_seen=0
        self.extra_last=None
        self.bend_votes=0
        self.bend_candidate=0.
        self.direct=None
        self.direct_age=99
        self.guard_track=None
        self.guard_candidate=None
        self.guard_motion=(0.,0.)
        self.guard_f=80/tan(.84)
        self.guard_rows=np.arange(45,67,2)
        self.guard_scale=(self.guard_f*cos(.23)-(self.guard_rows-59.5)*sin(.23))/(self.guard_f*cos(.23)+10.5*sin(.23))
        self.arc_rows=np.arange(51,110,2)
        self.arc_h=.127/(f*s+(self.arc_rows-59.5)*c)
        self.arc_x=.112+self.arc_h*(f*c-(self.arc_rows-59.5)*s)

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

    def extra_cylinder(self,rgb):
        a=rgb[42:97].astype(np.int16)
        g=np.max(np.abs(np.diff(a[:10],axis=1)),axis=2)
        support=(g[1:8]>5).sum(axis=0)
        peak=np.median(g[1:8],axis=0)
        cuts=np.flatnonzero((support>=5)&(peak>=6))+1
        if len(cuts)>60:
            cuts=np.sort(cuts[np.argsort(peak[cuts-1])[-60:]])
        best=None
        for l in cuts:
            for r in cuts[(cuts>=l+9)&(cuts<=l+47)]:
                w=int(r-l)
                p=(l+r)*.5-80
                if abs(p)>68:continue
                lo=int(l+max(2,w//5))
                hi=int(r-max(2,w//5))
                if hi-lo<4:continue
                b=a[:,lo:hi]
                stable=np.max(np.ptp(b[1:7],axis=0),axis=1)
                if np.median(stable)>12:continue
                v=np.max(np.abs(np.diff(b,axis=0)),axis=2)
                base=np.median(v,axis=1)
                start=max(6,int(.67*w))
                stop=min(len(base),int(1.13*w)+5)
                if start>=stop:continue
                j=start+int(np.argmax(base[start:stop]))
                if base[j]<5:continue
                if np.mean(np.max(v[max(0,j-1):j+2],axis=0)>5)<.65:continue
                if np.median(np.max(np.ptp(b[2:max(7,j-1)],axis=0),axis=1))>20:continue
                outer_l=a[2:7,max(0,l-3):l]
                outer_r=a[2:7,r:min(160,r+3)]
                if not outer_l.size or not outer_r.size:continue
                cl=np.median(np.max(np.abs(a[2:7,l+1]-np.median(outer_l,axis=1)),axis=1))
                cr=np.median(np.max(np.abs(a[2:7,r-2]-np.median(outer_r,axis=1)),axis=1))
                if min(cl,cr)<5:continue
                q=p*.01358
                expected=.92*w/(1.+q*q)**.5
                score=.25*w+min(45.,base[j])*.09+min(35.,min(cl,cr))*.09-.88*abs(j-expected)
                if best is None or score>best[0]:best=(score,p,w,j)
        if best is None:return None
        _,p,w,j=best
        q=p*.01358
        if w<=25 and abs(p)<42:
            z=.5*10.6/w+.5*(9.6/j+.025)
        else:
            f=80/tan(.84)
            v=j+42.5-59.5
            zbase=.127*(f*cos(.23)-v*sin(.23))/max(1.,f*sin(.23)+v*cos(.23))
            zw=10.6*(1.+q*q)**.5/w
            z=.65*(zbase+.067/(1.+q*q)**.5)+.35*zw
        return .112+z,z*q

    def detect(self,rgb):
        obj=self.cylinder(rgb)
        if obj is not None:
            self.extra_seen=0
            self.extra_last=None
            return obj
        obj=self.extra_cylinder(rgb)
        if obj is None:
            self.extra_seen=0
            self.extra_last=None
            return None
        if self.extra_last is not None and abs(obj[0]-self.extra_last[0]+.034)<.16 and abs(obj[1]-self.extra_last[1])<.12:
            self.extra_seen+=1
        else:self.extra_seen=1
        self.extra_last=obj
        return obj if self.extra_seen>=2 else None

    def arc_fit(self,rgb):
        img=rgb[self.arc_rows].astype(np.int16)
        diff=np.max(np.abs(np.diff(img,axis=1)),axis=2)
        ground=np.max(np.abs(img-self.ground),axis=2)<13
        bright=np.diff(img.mean(axis=2),axis=1)
        xx=[]
        yy=[]
        ss=[]
        for sign in (-1,1):
            if sign<0:
                mask=ground[:,:-1]&((bright>20)|((diff>8)&~ground[:,1:]))
                cut=1+np.argmax(mask,axis=1)
            else:
                mask=ground[:,1:]&((bright< -20)|((diff>8)&~ground[:,:-1]))
                cut=159-np.argmax(mask[:,::-1],axis=1)
            good=mask.any(axis=1)&(self.arc_x<1.08)
            xx.extend(self.arc_x[good])
            yy.extend(((cut-80)*self.arc_h)[good])
            ss.extend([sign]*int(good.sum()))
        if len(xx)<5:return None
        x=np.asarray(xx)
        y=np.asarray(yy)
        side=np.asarray(ss)
        if np.ptp(x)<.15:return None
        if self.lane_state is not None and self.side:
            d0,m0=self.lane_state
            t0=float(np.arctan(m0))
            k0=self.road_k if self.bending else 0.
            prior=np.array([.032,.075,.38]) if self.bending else np.array([.055,.14,.62])
        else:
            d0,t0=0.,0.
            k0=max(-1.6,min(1.6,self.curvature or 0.))
            prior=np.array([.095,.22,.85])
        anchor=np.array([d0,t0,k0])
        z=anchor.copy()
        penalty=(.013/prior)**2
        for iteration in range(6):
            d,t,k=z
            along=x*cos(t)+y*sin(t)
            normal=y*cos(t)-x*sin(t)-d
            rr=along*along+normal*normal-self.half*self.half
            res=normal-.5*k*rr-side*self.half
            scale=.10 if iteration<2 else .033
            weights=1./(1.+(res/scale)**2)
            weights*=np.minimum(1.,(.78/x)**2)
            jac=np.column_stack((1.-k*normal,along*(1.+k*d),.5*rr))
            matrix=jac.T@(weights[:,None]*jac)+np.diag(penalty)
            rhs=jac.T@(weights*res)+penalty*(anchor-z)
            try:inc=np.linalg.solve(matrix,rhs)
            except np.linalg.LinAlgError:return None
            z+=np.clip(inc,[-.10,-.22,-.65],[.10,.22,.65])
            z=np.clip(z,[-.40,-.98,-2.0],[.40,.98,2.0])
        d,t,k=map(float,z)
        along=x*cos(t)+y*sin(t)
        normal=y*cos(t)-x*sin(t)-d
        res=normal-.5*k*(along*along+normal*normal-self.half*self.half)-side*self.half
        good=np.abs(res)<.032
        if good.sum()<5 or np.ptp(x[good])<.16:return None
        if not self.side and abs(d)>.26:return None
        return d,t,k,int(good.sum()),float(np.ptp(x[good]))

    def geometry(self,rgb,side):
        straight=self.road_line(rgb,side)
        fit=self.arc_fit(rgb)
        self.fit_good=False
        self.fit_k=0.
        if fit is not None:
            d,t,k,n,span=fit
            reliable=n>=7 and span>.23
            if self.bending or (not side and ((reliable and abs(k)>.145) or straight is None)):
                self.fit_good=True
                self.fit_k=k
                return d/cos(t),tan(t)
            if side and reliable and abs(k)>.25:
                if k*self.bend_candidate>0 and abs(k-self.bend_candidate)<.55:
                    self.bend_votes+=1
                else:self.bend_votes=1
                self.bend_candidate=k
                if self.bend_votes>=3 or (straight is None and self.bend_votes>=2):
                    self.bending=True
                    self.road_k=k
                    self.fit_good=True
                    self.fit_k=k
                    self.turn_bias*=.25
                    self.trim*=.35
                    return d/cos(t),tan(t)
            else:self.bend_votes=0
        else:self.bend_votes=0
        if self.bending:return None
        return straight

    @staticmethod
    def project(x,y,lateral,m,k):
        norm=(1+m*m)**.5
        along=(x+m*y)/norm
        across=(y-m*x)/norm-lateral
        if abs(k)<.001:return along,across
        u=1.-k*across
        v=k*along
        distance=float(np.arctan2(v,u))/k
        offset=(2.*across-k*(along*along+across*across))/(1.+(u*u+v*v)**.5)
        return distance,offset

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
        if self.bending:advance/=max(.60,1.+self.road_k*lateral)
        if self.next_obj is not None:
            distance,offset=self.next_obj
            self.next_obj=(distance-advance,offset)
        if self.next_candidate is not None:
            distance,offset=self.next_candidate
            self.next_candidate=(distance-advance,offset)
        if self.travel>(1.12 if self.bending else .64) or self.missing>(5 if self.bending else 2):
            return
        obj=self.detect(rgb)
        if obj is None:
            self.next_count=max(0,self.next_count-1)
            return
        x,y=obj
        distance,offset=self.project(x,y,lateral,m,self.road_k if self.bending else 0.)
        if self.bending and .27<distance<1.24 and abs(distance-self.travel)<.26 and abs(offset-self.post_offset)<.195:
            self.direct=(x,y)
            self.direct_age=0
            self.travel+=.36*(distance-self.travel)
            self.post_offset+=.38*(offset-self.post_offset)
            if self.travel>.72 and self.side*self.post_offset>.078 and abs(lateral)<.13:
                self.side=-self.side
                self.switching=True
                self.trim=0.
            relative=self.side*self.post_offset
            desired=self.side*max(.108,min(.278,.259+(.83 if relative<0 else .48)*relative))
            self.shift+=.46*(desired-self.shift)
            return
        if abs(offset)>(.275 if self.bending else .245) or distance<.38 or distance-self.travel<.40:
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

    def near_obstacle(self,rgb):
        # Accumulate evidence for two vertical tangent rays. A vertical
        # world line moves toward the image centre below the horizon.
        a=rgb.astype(np.int16)
        f=self.guard_f
        c,s=cos(.23),sin(.23)
        rr=self.guard_rows
        g=np.max(np.abs(np.diff(a[rr],axis=1)),axis=2)
        columns=np.arange(1,160)
        predicted=np.rint(80+(columns[None,:]-80)*self.guard_scale[:,None]).astype(int)-1
        rows=np.arange(len(rr))[:,None]
        aligned=np.maximum.reduce([g[rows,np.clip(predicted+j,0,158)] for j in (-1,0,1)])
        fixed=np.maximum.reduce([g[:,np.clip(columns-1+j,0,158)] for j in (-1,0,1)])
        evidence=np.maximum(aligned,fixed)
        votes=(evidence>4).sum(axis=0)
        strength=np.median(evidence,axis=0)
        anchor=np.max(g[:4],axis=0)
        merit=votes+np.minimum(strength,45.)*.16+np.minimum(anchor,45.)*.13
        possible=np.flatnonzero((votes>=6)&(anchor>4))
        if len(possible)<2:return None
        cuts=[]
        for index in possible[np.argsort(merit[possible])[::-1]]:
            u=int(index)+1
            if all(abs(u-v)>2 for v in cuts):
                cuts.append(u)
                if len(cuts)>=18:break
        cuts.sort()
        if len(cuts)<2:return None
        vertical=np.max(np.abs(np.diff(a[43:116],axis=0)),axis=2)
        best=None
        focal=f*c+10.5*s
        for index,l in enumerate(cuts):
            for r in cuts[index+1:]:
                w=r-l
                if w<23 or w>75:continue
                if abs((l+r)*.5-80)>56:continue
                al=float(np.arctan((l-80)/focal))
                ar=float(np.arctan((r-80)/focal))
                beta=.5*(ar+al)
                radius=.072/max(.01,sin(.5*(ar-al)))
                z=radius*cos(beta)
                y=radius*sin(beta)
                if not .17<z<.445 or abs(y)>.31:continue
                # The front surface and centre plane bracket the likely
                # lower contour, including quantisation and partial shading.
                front=max(.095,z-.072*cos(beta))
                near=59.5+f*(.127*c-front*s)/(front*c+.127*s)
                far=59.5+f*(.127*c-z*s)/(z*c+.127*s)
                start=max(12,int(far)-47)
                stop=min(len(vertical),int(near)-37)
                if stop-start<3:continue
                cols=np.rint(np.linspace(l+.23*w,r-.23*w,11)).astype(int)
                mid=int(round((l+r)*.5))
                sample=a[46:57,cols]
                variation=np.max(np.ptp(sample,axis=0),axis=1)
                if np.median(variation)>24:continue
                window=vertical[start:stop,cols]
                peak=np.max(window,axis=0)
                hits=int(np.count_nonzero(peak>4))
                if hits<6:continue
                locations=np.argmax(window,axis=0)+start+43.5
                strong=peak>4
                bottom=float(np.median(locations[strong]))
                spread=float(np.median(np.abs(locations[strong]-bottom)))
                if spread>4.5 or bottom<far-5 or bottom>near+6:continue
                # Check that the interior occupies the area above the foot.
                end=max(55,min(90,int(bottom)-5))
                body=a[47:end,cols]
                changes=np.max(np.abs(body-np.median(body[:5],axis=0)),axis=2)
                if np.mean(changes<25)<.66:continue
                left=a[46:54,max(0,l-4):l]
                right=a[46:54,r:min(160,r+4)]
                if not left.size or not right.size:continue
                cl=float(np.median(np.max(np.abs(a[46:54,min(159,l+2)]-np.median(left,axis=1)),axis=1)))
                cr=float(np.median(np.max(np.abs(a[46:54,max(0,r-3)]-np.median(right,axis=1)),axis=1)))
                if min(cl,cr)<3:continue
                v=bottom-59.5
                foot=.127*(f*c-v*s)/max(1.,f*s+v*c)
                estimate=foot+.061*cos(beta)
                depth=.78*z+.22*max(z-.055,min(z+.055,estimate))
                lateral=depth*tan(beta)
                score=float(votes[l-1]+votes[r-1])+hits+.15*min(50.,float(np.median(peak)))+.12*min(45.,cl,cr)-1.2*spread-13.*abs(estimate-z)
                if best is None or score>best[0]:
                    best=(score,.112+depth,lateral)
        return best

    @staticmethod
    def guard_move(x,y,ds,da):
        x-=ds*cos(.5*da)
        y-=ds*sin(.5*da)
        return x*cos(da)+y*sin(da),y*cos(da)-x*sin(da)

    def step(self,rgb):
        ds,da=self.guard_motion
        if self.guard_track is not None:
            x,y,side=self.guard_track
            x,y=self.guard_move(x,y,ds,da)
            self.guard_track=(x,y,side) if x>-.075 else None
        if self.guard_track is None:
            left,right=self.normal_step(rgb)
        else:
            left,right=self.follow(rgb)
        nominal=(left-right)/max(.001,.084*(left+right))
        if not self.side:
            obs=self.near_obstacle(rgb)
            prior=self.guard_candidate
            self.guard_candidate=None
            if obs is not None:
                confidence,px,py=obs
                self.guard_candidate=(px,py)
                if self.guard_track is not None:
                    x,y,side=self.guard_track
                    if abs(px-x)<.085 and abs(py-y)<.065:
                        self.guard_track=(.68*x+.32*px,.68*y+.32*py,side)
                elif prior is not None:
                    ox,oy=self.guard_move(prior[0],prior[1],ds,da)
                    if abs(px-ox)<.075 and abs(py-oy)<.055:
                        x=.58*px+.42*ox
                        y=.58*py+.42*oy
                        u=1.-nominal*y
                        gap=(2.*y-nominal*(x*x+y*y))/(1.+(u*u+(nominal*x)**2)**.5)
                        if .275<x<.505 and abs(gap)<.179 and confidence>24.:
                            # Prefer the side requiring less departure from
                            # the road-following arc, with a heading tie-break.
                            side=-1 if gap>0 else 1
                            if abs(gap)<.032 and abs(y)>.035:
                                side=-1 if y>0 else 1
                            self.guard_track=(x,y,side)
                            self.previous_obj=None
                            self.confirm=0
        else:
            self.guard_candidate=None
        if self.guard_track is not None:
            x,y,side=self.guard_track
            speed=.5*(left+right)
            k=nominal
            if x>.105:
                # A circle tangent to the inflated obstacle gives a lower
                # bound on steering away from it in the chosen direction.
                clearance=.207
                deficit=clearance+side*y
                den=x*x+y*y-clearance*clearance
                if den>.012:
                    bound=2.*deficit/den
                elif deficit>0:
                    bound=3.75
                else:
                    bound=-.4
                bound=max(-2.6,min(3.75,bound))
                k=side*max(side*nominal,bound)
                speed=min(speed,5.65 if abs(k)>2.4 else 6.35)
            elif x>-.035:
                # Avoid turning the rear corner into a just-passed post.
                room=-side*y-.173
                if room<.045:
                    k=side*max(side*nominal,-max(.15,19.*max(0.,room)))
                speed=min(speed,6.25)
            k=max(-3.75,min(3.75,k))
            speed=min(speed,10.95/(1.+.084*abs(k)))
            left,right=speed*(1.+.084*k),speed*(1.-.084*k)
        left=max(-11.,min(11.,float(left)))
        right=max(-11.,min(11.,float(right)))
        self.guard_motion=(.00225*(left+right),.0045*(left-right)/.168)
        return left,right

    def normal_step(self,rgb):
        left,right=self.follow(rgb)
        if self.done:
            return left,right
        if self.side==0:
            self.bending=False
            self.road_k=0.
            self.bend_votes=0
            obj=self.detect(rgb)
            if obj is None:
                self.confirm=0
                self.previous_obj=None
                return left,right
            x,y=obj
            line=self.geometry(rgb,0)
            if line is None:
                self.confirm=0
                self.previous_obj=None
                return left,right
            d,m=line
            norm=(1+m*m)**.5
            distance,offset=self.project(x,y,d/norm,m,self.fit_k if self.fit_good else 0.)
            if abs(offset)>(.30 if self.fit_good else .27) or distance<(.32 if self.fit_good else .40) or (self.fit_good and distance>1.42):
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
            self.bending=self.fit_good
            self.road_k=self.fit_k if self.bending else 0.
            self.post_offset=offset
            self.direct=(x,y)
            self.direct_age=0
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
        factor=max(.60,1.+self.road_k*lateral) if self.bending else 1.
        bend=self.road_k*ds*cos(angle)/factor if self.bending else 0.
        middle=angle+.5*(bend-delta)
        lateral+=ds*sin(middle)
        m=tan(max(-1.03,min(1.03,angle+bend-delta)))
        self.travel-=ds*cos(middle)/factor
        if self.direct is not None:
            px,py=self.direct
            px-=ds*cos(.5*delta)
            py-=ds*sin(.5*delta)
            self.direct=(px*cos(delta)+py*sin(delta),py*cos(delta)-px*sin(delta))
            self.direct_age+=1
        self.lane_state=(lateral,m)
        line=self.geometry(rgb,self.side)
        if line is not None:
            d,measured=line
            observed=d/(1+measured*measured)**.5
            if self.bending and self.fit_good:
                self.road_k+=.55*max(-.50,min(.50,self.fit_k-self.road_k))
            if ds>.02 and self.missing==0 and abs(measured-m)<.095 and abs(observed-lateral)<.045 and abs(self.last_turn)<2.1:
                innovation=float(np.arctan(measured)-np.arctan(m))
                gain=.82 if self.bending else 1.65
                self.turn_bias=max(-.65,min(.65,self.turn_bias+gain*innovation))
            lateral+=.62*(observed-lateral)
            m+=.58*(measured-m)
            self.missing=0
        else:
            self.missing+=1
        self.lane_state=(lateral,m)
        self.preview_post(rgb,ds,lateral,m)
        handoff=.18
        if self.bending and self.next_obj is not None:
            nd,no=self.next_obj
            if nd<1.12 and self.side*no>.062:handoff=.145
            elif self.side*no<=.04:handoff=.165
        if self.next_obj is not None and self.travel< -handoff:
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
                self.post_offset=offset
                self.direct=None
                self.direct_age=99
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
            self.bending=False
            self.road_k=0.
            self.extra_seen=0
            self.extra_last=None
            self.direct=None
            self.direct_age=99
            self.bend_votes=0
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
        if self.bending:
            road_turn=self.road_k/max(.60,1.+self.road_k*lateral)
            k+=road_turn
            if self.direct is not None and self.direct_age<=5 and .15<self.travel<.85:
                px,py=self.direct
                if .20<px<.87 and abs(py)<.58:
                    horizon=max(.12,px-.055)
                    predicted=-self.side*py+.5*self.side*road_turn*horizon*horizon
                    needed=.222-predicted
                    room=.295+self.side*lateral
                    if needed>0 and room>.018:
                        required=2.*needed/max(.065,horizon*horizon)
                        floor=self.side*road_turn+min(2.55,required)
                        weight=min(1.,max(0.,(.87-px)/.25))*min(1.,room/.072)
                        k+=self.side*weight*min(1.65,max(0.,floor-self.side*k))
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
        limit=3.45 if self.switching else (3.22 if self.bending else 2.8)
        self.curvature=max(-limit,min(limit,k))
        turn=self.curvature*.084*1.09
        speed=7.6 if abs(self.curvature)<1.6 else 6.8
        if self.switching and abs(self.curvature)>2.2:
            speed=6.1
        if self.bending and abs(self.road_k)>.55:
            speed=min(speed,6.65)
        if self.bending and .12<self.travel<.65 and abs(self.curvature)>2.15:
            speed=min(speed,5.95)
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
