def update(state, rows):
    db=state.setdefault('db',{})
    active=state.get('active',0)
    batch=''
    for r in rows:
        v=str(r['version'])
        batch=v
        tab=db.setdefault(v,{})
        i=str(r['id'])
        p=None if r['post'] is None else float(r['post'])
        z=[bool(r['ok']),float(r['edge']),p,float(r['sec']),float(r['s']),1]
        if i in tab:
            a=tab[i]
            z[0]=a[0] and z[0]
            z[1]=min(a[1],z[1])
            if a[2] is not None:
                z[2]=a[2] if p is None else min(a[2],p)
            z[3]=max(a[3],z[3])
            z[4]=min(a[4],z[4])
            z[5]=a[5]+1
        tab[i]=z
    hist={}
    for v in ['H','J','K']:
        for i,z in db.get(v,{}).items():
            if not i.startswith('R') or not z[0]:continue
            if i not in hist:
                hist[i]=[z[1],z[2]]
            else:
                h=hist[i]
                h[0]=max(h[0],z[1])
                if z[2] is not None:h[1]=z[2] if h[1] is None else max(h[1],z[2])
    def margin(z):
        return z[1] if z[2] is None else min(z[1],z[2])
    def reason(z):
        if z[2] is not None and z[2]<=0:return 'P'
        if z[1]<=0:return 'E'
        if z[3]>=35.9:return 'T'
        return 'P?' if z[2] is not None and z[2]<z[1] else 'E?'
    def mm(x):
        return None if x is None else round(1000*x,2)
    def brief(i,z):
        return [i,'+' if z[0] else reason(z),mm(z[1]),mm(z[2]),round(z[4],2),round(z[3],2)]
    def summary(tab):
        out=[]
        for prefix in ['R','D']:
            zs=[z for i,z in tab.items() if i.startswith(prefix)]
            good=[z for z in zs if z[0]]
            posts=[z[2] for z in good if z[2] is not None]
            fail={}
            for z in zs:
                if not z[0]:
                    f=reason(z)
                    fail[f]=fail.get(f,0)+1
            out.append([prefix,len(good),len(zs),mm(min([z[1] for z in good],default=None)),mm(min(posts,default=None)),round(max([z[3] for z in good],default=0),2),fail])
        return out
    def rank(tab):
        good=[z for z in tab.values() if z[0]]
        risk=sorted(margin(z) for z in good)
        return [len(good),sum(1 for i,z in tab.items() if i.startswith('R') and z[0]),sum(min(8.,z[4]) for z in tab.values() if not z[0]),risk[:12],sum(min(.1,x) for x in risk),-sum(z[3] for z in good)]
    def gates(base,cand):
        bad=[]
        for i,a in base.items():
            b=cand.get(i)
            if b is None:
                bad.append([10000,i,'missing'])
                continue
            if a[0] and not b[0]:
                bad.append([9000,i,'fail',reason(b),round(b[4],2)])
                continue
            if not i.startswith('R'):continue
            if not a[0] and b[0]:continue
            h=hist.get(i,[None,None])
            for j,name in [(1,'E'),(2,'P')]:
                x,y=a[j],b[j]
                if x is None:continue
                if y is None:
                    bad.append([8000,i,name+' missing'])
                    continue
                ref=h[j-1]
                loss=x-y
                gap=0 if ref is None else max(0.,ref-y)-max(0.,ref-x)
                if (a[0] and loss>1e-9) or gap>1e-9:
                    bad.append([mm(max(loss,gap)),i,name,mm(x),mm(y)])
            if not a[0] and not b[0] and b[4]+1e-6<a[4]:
                bad.append([1000*(a[4]-b[4]),i,'progress',round(a[4],2),round(b[4],2)])
        bad.sort(key=lambda x:-x[0])
        return bad
    base=db.get('0',{})
    ready=sum(i.startswith('R') for i in base)>=236 and sum(i.startswith('D') for i in base)>=12
    checks={}
    if ready:
        chosen=0
        for n in [1,2]:
            key=str(n)
            if key not in db:continue
            cand=db[key]
            cur=db[str(chosen)]
            bad=gates(cur,cand)
            if chosen!=0:
                extra=gates(base,cand)
                seen=[x[1:3] for x in bad]
                bad.extend(x for x in extra if x[1:3] not in seen)
            comparable={i:cand[i] for i in base if i in cand}
            old={i:cur[i] for i in base if i in cur}
            better=len(comparable)==len(base) and rank(comparable)>rank(old)
            checks[key]=[chosen,len(bad),better,bad[:7]]
            if not bad and better:chosen=n
        active=chosen
    else:active=0
    state['active']=active
    tab=db.get(batch,{})
    failures=sorted([(i,z) for i,z in tab.items() if not z[0]],key=lambda x:(not x[0].startswith('D'),x[1][4],x[0]))
    weak=sorted([(i,z) for i,z in tab.items() if z[0] and i.startswith('R')],key=lambda x:margin(x[1]))
    gaps=[]
    for i,h in hist.items():
        z=tab.get(i)
        if z is None:continue
        if not z[0]:gaps.append([9999,i,'fail'])
        else:
            for j in [0,1]:
                if h[j] is not None and z[j+1] is not None and h[j]>z[j+1]+1e-9:
                    gaps.append([mm(h[j]-z[j+1]),i,'EP'[j]])
    gaps.sort(key=lambda x:-x[0])
    report={'batch':batch,'active':active,'summary_R_D_ok_total_edgeMM_postMM_maxSec_fail':summary(tab),'gate_base_count_better_examples':checks,'failure_id_type_edgeMM_postMM_s_sec':[brief(i,z) for i,z in failures[:14]],'D':[brief(i,tab[i]) for i in sorted(tab) if i.startswith('D')],'weakR':[brief(i,z) for i,z in weak[:8]],'history_success_ids':len(hist),'history_gaps_count_top':[len(gaps),gaps[:5]],'versions':{v:[sum(z[0] for z in t.values()),len(t)] for v,t in db.items()}}
    return [state,report,active]