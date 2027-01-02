def update(state, rows):
    hist=state.setdefault('hist',{})
    batch=state.get('batch',0)+1
    state['batch']=batch
    def mm(x):
        return None if x is None else int(round(1000*x))
    def margin(r):
        return min(r[2],r[1] if r[1] is not None else 9999)
    def reason(r):
        if r[0]:return 'OK'
        if r[1] is not None and r[1]<=0:return 'P'
        if r[2]<=0:return 'E'
        if r[3]>=359:return 'T'
        if r[1] is not None and r[1]<r[2]:return 'p'
        return 'e'
    def desc(i,r):
        return i+':'+reason(r)+','+('-' if r[1] is None else str(r[1]))+','+str(r[2])+','+str(r[3])+','+str(r[4])
    def best(a):
        return max(a,key=lambda r:(r[0],margin(r) if r[0] else r[4],-r[3]))
    counts={}
    current=[]
    regress=[]
    gains=[]
    versions=[]
    for row in rows:
        i=row['id']
        v=str(row['version'])
        if v not in versions:versions.append(v)
        r=[bool(row['ok']),mm(row['post']),mm(row['edge']),int(round(row['sec']*10)),int(round(row['s']*100)),v,batch]
        a=hist.setdefault(i,[])
        old=best(a) if a else None
        if old is not None:
            good=[z for z in a if z[0]]
            if good:
                pmax=max([z[1] for z in good if z[1] is not None] or [-9999])
                emax=max(z[2] for z in good)
                dp=r[1]-pmax if r[1] is not None and pmax!=-9999 else 0
                de=r[2]-emax
                dm=margin(r)-margin(old)
                if not r[0] or dm<0 or dp<0 or de<0:
                    regress.append((0 if not r[0] else 1,dm,min(dp,de),i+' '+reason(r)+' dM/P/E='+str(dm)+'/'+str(dp)+'/'+str(de)))
            elif r[0]:gains.append(i)
        a.append(r)
        key=reason(r)
        counts[key]=counts.get(key,0)+1
        current.append((i,r))
    risk=[]
    groups={}
    for i,a in hist.items():
        if not i.startswith('R'):continue
        b=best(a)
        last=a[-1]
        good=[z for z in a if z[0]]
        mixed=bool(good) and len(good)<len(a)
        typ='N' if last[1] is None else 'P'
        g=groups.setdefault(typ,[0,0,0,0])
        g[0]+=1
        g[1]+=int(bool(good))
        g[2]+=int(last[0])
        g[3]+=int(mixed)
        if good and not last[0]:rank=0
        elif good and margin(last)<15:rank=1
        elif mixed:rank=2
        elif good and margin(last)<35:rank=3
        elif not good:rank=4
        else:rank=5
        summary=i+''.join('/'+z[5]+reason(z)+str(margin(z)) for z in a[-4:])
        risk.append((rank,margin(last) if good else -last[4],summary))
    report={'batch':batch,'v':versions,'n':len(rows),'result':counts,'R_total_everOK_lastOK_mixed':groups}
    if batch>=4 or any(i.startswith('D') for i,r in current):
        report['id_status_postMM_edgeMM_timeDS_sCM']=[desc(i,r) for i,r in current]
    else:
        report['fail']=[desc(i,r) for i,r in sorted(current,key=lambda t:-t[1][4]) if not r[0]][:14]
    report['regress']=[t[3] for t in sorted(regress)[:10]]
    report['fixed']=gains[:16]
    report['risk_version_status_minMM']=[t[2] for t in sorted(risk)[:(16 if batch<=3 else 9)]]
    return [state,report]