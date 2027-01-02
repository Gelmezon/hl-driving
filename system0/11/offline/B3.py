def update(state, rows):
    if not state:
        state={'data':{},'active':0,'batches':{},'order':[]}
    data=state['data']
    touched=[]
    for row in rows:
        v=str(row['version'])
        key=str(row['id'])
        if v not in data:
            data[v]={}
            state['order'].append(v)
        if v not in touched:
            touched.append(v)
        p=row['post']
        p=None if p is None else float(p)
        a=[bool(row['ok']),p,float(row['edge']),float(row['sec']),float(row['s']),1]
        old=data[v].get(key)
        if old is not None:
            a[0]=a[0] and old[0]
            if old[1] is not None:
                a[1]=old[1] if p is None else min(old[1],p)
            a[2]=min(old[2],a[2])
            a[3]=max(old[3],a[3])
            a[4]=min(old[4],a[4])
            a[5]=old[5]+1
        data[v][key]=a
    for v in touched:
        state['batches'][v]=state['batches'].get(v,0)+1
    def hist(k):
        return k.startswith('R')
    def margin(a):
        return min(a[2],a[1] if a[1] is not None else 1.0)
    def mm(x):
        return None if x is None else round(x*1000,1)
    def brief(k,a):
        return [k,int(a[0]),mm(a[1]),mm(a[2]),round(a[3],2),round(a[4],3)]
    def stats(d,keys):
        z=[d[k] for k in keys if k in d]
        if not z:
            return [0,0,0,None,None,None,None]
        ps=[a[1] for a in z if a[1] is not None]
        return [sum(1 for a in z if a[0]),len(z),sum(1 for a in z if margin(a)<.015),mm(min(ps)) if ps else None,mm(min(a[2] for a in z)),round(max(a[3] for a in z),2),round(sum(a[4] for a in z)/len(z),3)]
    archive=[v for v in state['order'] if v not in ['0','1','2']]
    base=data.get('0',{})
    allr=sorted(set(k for d in data.values() for k in d if hist(k)))
    alld=sorted(set(k for d in data.values() for k in d if k.startswith('D')))
    refs={}
    for k in allr:
        candidates=[data[v][k] for v in archive+['0'] if v in data and k in data[v]]
        if candidates:
            refs[k]=max(candidates,key=lambda a:(int(a[0]),margin(a) if a[0] else a[4],margin(a),-a[3]))
    def safety(a):
        if not a[0]:
            return -1
        m=margin(a)
        if m<.005:return 0
        if m<.015:return 1
        if m<.03:return 2
        if m<.05:return 3
        return 4
    def compare(d,ref,keys):
        losses=[]
        wins=[]
        drops=[]
        gains=[]
        raw=[]
        for k in keys:
            if k not in ref or k not in d:continue
            a=d[k]
            b=ref[k]
            if b[0] and not a[0]:losses.append(k)
            if a[0] and not b[0]:wins.append(k)
            if a[0] and b[0]:
                diff=margin(a)-margin(b)
                if diff<-.000001:raw.append([k,mm(diff)])
                if safety(a)<safety(b):drops.append([k,mm(margin(b)),mm(margin(a))])
                if safety(a)>safety(b):gains.append(k)
        raw.sort(key=lambda x:x[1])
        drops.sort(key=lambda x:x[2]-x[1])
        return [losses,wins,drops,gains,raw]
    def gate(d,ref,keys):
        bad=[]
        for k in keys:
            if k not in ref:continue
            if k not in d:
                bad.append([k,'missing'])
                continue
            a,b=d[k],ref[k]
            if b[0] and not a[0]:
                bad.append([k,'fail'])
                continue
            if b[0]:
                if a[2]+.000001<min(.05,b[2]):bad.append([k,'edge',mm(b[2]),mm(a[2])])
                if b[1] is not None and (a[1] is None or a[1]+.000001<min(.05,b[1])):bad.append([k,'post',mm(b[1]),mm(a[1])])
            elif not a[0] and (a[4]+.01<b[4] or (margin(b)>=0 and margin(a)<0)):
                bad.append([k,'progress',round(b[4],2),round(a[4],2)])
        return bad
    def rank(d):
        r=[d[k] for k in allr if k in d]
        q=[d[k] for k in alld if k in d]
        z=r+q
        return [sum(int(a[0]) for a in r),sum(int(a[0]) for a in q),sum(safety(a) for a in r),sum(safety(a) for a in q),round(sum(min(8.,a[4]) for a in z if not a[0]),4),round(sum(min(.075,margin(a)) for a in z if a[0]),6),-round(sum(a[3] for a in z if a[0]),3)]
    eligible=[]
    audit={}
    available=[v for v in ['0','1','2'] if v in data]
    active=0
    if base:
        eligible=['0']
        for v in available:
            d=data[v]
            complete=len(allr)>=236 and len(alld)>=12 and all(k in d and k in base for k in allr+alld)
            br=gate(d,base,allr)
            hr=gate(d,refs,allr)
            dr=gate(d,base,alld)
            inherited=gate(base,refs,allr)
            inherited_keys=set(x[0] for x in inherited)
            extra=[x for x in hr if x[0] not in inherited_keys]
            protected=[]
            for k in inherited_keys:
                if k not in d or k not in base or k not in refs:continue
                a,b,h=d[k],base[k],refs[k]
                if h[0] and not b[0] and not a[0] and a[4]+.001<b[4]:protected.append(k)
                if h[0] and b[0] and a[0]:
                    if min(.05,h[2],a[2])+.000001<min(.05,h[2],b[2]):protected.append(k)
                    if h[1] is not None and b[1] is not None and (a[1] is None or min(.05,h[1],a[1])+.000001<min(.05,h[1],b[1])):protected.append(k)
            devloss=[x for x in dr if x[1]=='fail']
            good=complete and not br and not extra and not protected and not devloss
            audit[v]=[int(complete),len(br),len(hr),len(extra),len(devloss),int(good),rank(d)]
            if v!='0' and good:eligible.append(v)
        active=int(max(eligible,key=lambda v:(rank(data[v]),-int(v))))
        previous=str(state.get('active',0))
        if previous in eligible and previous!=str(active):
            regress=gate(data[str(active)],data[previous],allr)
            if regress and previous!='0':active=int(previous)
    state['active']=active
    current=touched[-1] if touched else (state['order'][-1] if state['order'] else '')
    d=data.get(current,{})
    ref=base if base else refs
    c=compare(d,ref,allr)
    h=compare(d,refs,allr)
    failures=[k for k in allr if k in d and not d[k][0]]
    failures.sort(key=lambda k:(d[k][4],margin(d[k])))
    danger=[k for k in allr if k in d and d[k][0]]
    danger.sort(key=lambda k:margin(d[k]))
    def reasons(keys):
        out=[0,0,0,0]
        for k in keys:
            a=d[k]
            if a[1] is not None and a[1]<=.001:out[0]+=1
            elif a[2]<=.001:out[1]+=1
            elif a[3]>=35.9:out[2]+=1
            else:out[3]+=1
        return out
    bands=[0]*8
    for k in failures:bands[min(7,max(0,int(d[k][4])))]+=1
    report={'version':current,'active':active,'eligible':eligible,'stats_R_D_pass_total_under15mm_minPost_minEdge_maxSec_meanS':{v:[stats(data[v],allr),stats(data[v],alld)] for v in state['order']},'audit_complete_baseViol_histViol_newHistViol_Dlost_accept_rank':audit,'Rfail_post_edge_time_other':reasons(failures),'Rfail_by_meter':bands,'vs0_lost_won_bandDown_bandUp_rawDown':[len(x) for x in c],'vsHistory_same':[len(x) for x in h],'lost':c[0][:20],'won':c[1][:20],'worstDrop_mm':c[4][:10],'gateExamples':gate(d,base,allr)[:10],'Rfail_id_ok_postMM_edgeMM_sec_s':[brief(k,d[k]) for k in failures[:14]],'Rclosest':[brief(k,d[k]) for k in danger[:8]],'D':[brief(k,d[k]) for k in alld if k in d],'historyGap':gate(d,refs,allr)[:10]}
    return [state,report,active]