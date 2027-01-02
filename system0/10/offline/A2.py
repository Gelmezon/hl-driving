def update(state, rows):
    hist=state.get('hist',{})
    batch=state.get('batch',0)+1
    def margin(r):
        return min(r[2] if r[2] is not None else 1.0,r[3])
    def quality(r):
        if not r[1]:
            return (0,r[5],margin(r))
        return (1,min(margin(r),.085),margin(r),-r[4])
    def mm(x):
        return None if x is None else round(x*1000)
    def compact(i,r):
        return [i,int(r[1]),mm(r[2]),mm(r[3]),round(r[4],2),round(r[5],2)]
    def reason(r):
        if r[1]: return 'ok'
        if r[2] is not None and r[2]<=.001: return 'post'
        if r[3]<=.001: return 'edge'
        if r[4]>=35.9: return 'time'
        return 'other'
    groups={}
    regress=[]
    improved=[]
    current=[]
    for a in rows:
        i=a['id']
        r=[a['version'],a['ok'],a['post'],a['edge'],a['sec'],a['s']]
        old=hist.get(i,[])
        if old:
            best=max(old,key=quality)
            if best[1]:
                dp=0 if best[2] is None or r[2] is None else best[2]-r[2]
                de=best[3]-r[3]
                dm=margin(best)-margin(r)
                risk=max(dm,dp if r[2] is not None and r[2]<.065 else 0,de if r[3]<.065 else 0)
                if not r[1] or risk>.004:
                    regress.append((int(not r[1]),risk,[i,best[0],mm(best[2]),mm(best[3]),int(r[1]),mm(r[2]),mm(r[3])]))
            if r[1] and (not best[1] or margin(r)>margin(best)+.008):
                improved.append(i)
        hist.setdefault(i,[]).append(r)
        key=r[0]+'_'+i[:1]+('_clear' if r[2] is None else '_post')
        g=groups.setdefault(key,[0,0,0,0,0,0,0,0])
        g[0]+=1
        g[1]+=int(r[1])
        why=reason(r)
        if why!='ok': g[{'post':2,'edge':3,'time':4,'other':5}[why]]+=1
        g[6]+=int(r[1] and margin(r)<.025)
        g[7]+=r[4]
        current.append((i,r))
    for g in groups.values(): g[7]=round(g[7]/g[0],2)
    state['hist']=hist
    state['batch']=batch
    dev=[compact(i,r) for i,r in current if i.startswith('D')]
    oldrows=[(i,r) for i,r in current if i.startswith('R')]
    oldrows.sort(key=lambda z:(int(z[1][1]),margin(z[1]),z[1][5]))
    regress.sort(key=lambda z:(-z[0],-z[1]))
    watch=[]
    for i,rs in hist.items():
        if not i.startswith('R'): continue
        best=max(rs,key=quality)
        last=rs[-1]
        if not best[1]: continue
        gap=margin(best)-margin(last)
        score=(100 if not last[1] else 0)+max(0,gap)*100+max(0,.065-margin(last))*100+(1 if last[2] is not None else 0)
        watch.append((score,[i,best[0],mm(best[2]),mm(best[3]),last[0],int(last[1]),mm(last[2]),mm(last[3])]))
    watch.sort(key=lambda z:-z[0])
    report={'batch':batch,'stats_n_ok_hit_out_time_other_tight_avgsec':groups,'D_id_ok_postmm_edgemm_sec_s':dev[:12],'reg_id_best_bp_be_ok_p_e':[z[2] for z in regress[:8]],'R': [compact(i,r) for i,r in oldrows[:8]],'watch_best_last':[z[1] for z in watch[:8]],'gain':improved[:12]}
    if len(current)>20:
        report['R']=[compact(i,r) for i,r in oldrows[:12]]
    return [state,report]