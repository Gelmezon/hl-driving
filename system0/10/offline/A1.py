def update(state, rows):
    hist=state.setdefault('hist',{})
    batch=state.get('batch',0)+1
    state['batch']=batch
    def mm(x):
        return None if x is None else round(x*1000)
    def margin(a):
        return min(a[2],a[1] if a[1] is not None else 10000)
    def rank(a):
        if a[0]:
            return (1,margin(a),-a[3])
        return (0,a[4],margin(a))
    def reason(a):
        if a[0]:return 'ok'
        if a[1] is not None and a[1]<=0:return 'P'
        if a[2]<=0:return 'E'
        if a[3]>=359:return 'T'
        return 'p' if a[1] is not None and a[1]<a[2] else 'e'
    def fmt(i,a):
        return [i,reason(a),a[1],a[2],a[3],a[4]]
    current=[]
    regress=[]
    gains=[]
    counts={}
    for r in rows:
        i=r['id']
        v=r['version']
        a=[int(r['ok']),mm(r['post']),mm(r['edge']),round(r['sec']*10),round(r['s']*100),v,batch]
        h=hist.setdefault(i,[])
        if h:
            b=max(h,key=rank)
            if b[0] and not a[0]:
                regress.append((10000,i,b,a))
            elif b[0] and a[0]:
                dp=0 if b[1] is None or a[1] is None else b[1]-a[1]
                de=b[2]-a[2]
                loss=margin(b)-margin(a)
                if loss>2 or (max(dp,de)>8 and margin(a)<35):
                    regress.append((max(loss,min(50,max(dp,de))),i,b,a))
            elif not b[0] and a[0]:gains.append(i)
        h.append(a)
        current.append((i,a))
        k=reason(a)
        counts[k]=counts.get(k,0)+1
    report={'batch':batch,'n':len(rows),'result':counts,'units':'id,status,post_mm,edge_mm,time_ds,s_cm; P=post E=edge T=time lowercase=likely'}
    if rows:report['v']=rows[0]['version']
    dev=[fmt(i,a) for i,a in current if i.startswith('D')]
    if dev:report['D']=dev
    if regress:
        report['regN']=len(regress)
        report['reg']=[[i,b[5],b[1],b[2],reason(a),a[1],a[2]] for loss,i,b,a in sorted(regress,reverse=True)[:8]]
    if gains:report['gain']=[len(gains),gains[:10]]
    old=[(i,a) for i,a in current if i.startswith('R')]
    if old:
        old.sort(key=lambda z:(z[1][0],margin(z[1]) if z[1][0] else z[1][4]))
        report['R']=[fmt(i,a) for i,a in old[:8 if dev else 16]]
        for label,group in [('post',[a for i,a in old if a[1] is not None]),('bare',[a for i,a in old if a[1] is None])]:
            if group:
                good=[a for a in group if a[0]]
                report[label]=[len(good),len(group),min([margin(a) for a in good] or [None]),max([a[3] for a in good] or [None])]
    risk=[]
    for i,h in hist.items():
        if not i.startswith('R'):continue
        b=max(h,key=rank)
        a=h[-1]
        if not a[0]:score=1000+500*b[0]+a[4]/100
        else:score=100-min(150,margin(a))+max(0,margin(b)-margin(a))*2+max(0,a[3]-320)
        if a[1] is not None:score+=12
        risk.append((score,i,a,b))
    risk.sort(reverse=True)
    if risk:report['watch']=[[i,reason(a),a[1],a[2],b[5],margin(b)] for score,i,a,b in risk[:8]]
    if dev:
        seen={}
        for i,h in hist.items():
            if i.startswith('D'):
                for a in h:
                    q=seen.setdefault(a[5],[0,0,0,0])
                    q[0]+=a[0];q[1]+=1;q[2]+=int(a[0] and margin(a)>=15);q[3]+=a[4]
        report['Dversions']=seen
    return [state,report]