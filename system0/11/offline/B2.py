def update(state, rows):
    if 'data' not in state:
        state={'data':{},'active':0,'batches':0}
    data=state['data']
    state['batches']+=1
    def num(x,default):
        if x is None:
            return default
        x=float(x)
        return x if -1000000<x<1000000 else default
    for r in rows:
        v=str(r['version'])
        i=str(r['id'])
        a=[bool(r['ok']),num(r['post'],-1.) if r['post'] is not None else None,num(r['edge'],-1.),num(r['sec'],1000.),num(r['s'],0.)]
        data.setdefault(v,{}).setdefault(i,[]).append(a)
    def aggregate(records):
        posts=[a[1] for a in records if a[1] is not None]
        return [all(a[0] for a in records),min(posts) if posts else None,min(a[2] for a in records),max(a[3] for a in records),min(a[4] for a in records)]
    table={v:{i:aggregate(rs) for i,rs in group.items()} for v,group in data.items()}
    hist=[v for v in ['H','J','K'] if v in table]
    versions=sorted(int(v) for v in table if v in ['0','1','2'])
    ids=sorted(set(i for g in table.values() for i in g if i.startswith('R')))
    dev=sorted(set(i for g in table.values() for i in g if i.startswith('D')))
    def margin(a):
        return min(a[2],a[1] if a[1] is not None else 1.)
    def failure(a):
        if a[0]:return 'ok'
        if a[1] is not None and a[1]<=0:return 'post'
        if a[2]<=0:return 'edge'
        if a[3]>=35.9:return 'time'
        if a[1] is not None and a[1]<a[2]:return 'near_post'
        return 'near_edge'
    def safety(a):
        return [int(a[0]),int(a[2]>0),int(a[1] is None or a[1]>0)]
    def brief(a):
        return [int(a[0]),None if a[1] is None else round(a[1],4),round(a[2],4),round(a[3],2),round(a[4],3)]
    def stats(g,keys):
        aa=[g[i] for i in keys if i in g]
        good=[a for a in aa if a[0]]
        ps=[a[1] for a in aa if a[1] is not None]
        fail={}
        for a in aa:
            if not a[0]:
                f=failure(a)
                fail[f]=fail.get(f,0)+1
        return {'n':len(aa),'ok':len(good),'fail':fail,'post_min':round(min(ps),4) if ps else None,'edge_min':round(min([a[2] for a in aa] or [0.]),4),'tight':sum(margin(a)<.02 for a in good),'max_sec':round(max([a[3] for a in good] or [0.]),2)}
    baseline=table.get('0',{})
    refs={}
    for i in ids:
        past=[table[v][i] for v in hist if i in table[v]]
        if i in baseline:past.append(baseline[i])
        if past:refs[i]=past
    def violations(g,extra):
        bad=[]
        for i in ids:
            if i not in g:
                bad.append([i,'missing'])
                continue
            a=g[i]
            reasons=[]
            past=refs.get(i,[])[:]
            if i in extra:past.append(extra[i])
            for b in past:
                if b[0] and not a[0]:reasons.append('pass')
                if a[0] and not b[0]:continue
                if b[2]>0 and a[2]<=0:reasons.append('edge_hit')
                if b[1] is not None and (a[1] is None or (b[1]>0 and a[1]<=0)):reasons.append('post_hit')
                if not a[0] and not b[0] and a[4]+.001<b[4]:reasons.append('progress')
            for source in [baseline,extra]:
                if i not in source:continue
                b=source[i]
                if a[0] and not b[0]:continue
                if a[2]+.000001<b[2]:reasons.append('edge_margin')
                if b[1] is not None and (a[1] is None or a[1]+.000001<b[1]):reasons.append('post_margin')
            if reasons:bad.append([i,sorted(set(reasons)),brief(a),brief(baseline[i]) if i in baseline else None])
        return bad
    def score(g):
        rr=[g[i] for i in ids if i in g]
        dd=[g[i] for i in dev if i in g]
        good=[a for a in dd if a[0]]
        return [sum(a[0] for a in rr),len(good),sum(a[2]>0 and (a[1] is None or a[1]>0) for a in dd),round(sum(min(8.,a[4]) for a in dd),4),round(min([margin(a) for a in good] or [-1.]),5),round(sum(min(.06,margin(a)) for a in good),5),round(-sum(a[3] for a in good),3)]
    previous=state.get('active',0)
    incumbent=table.get(str(previous),baseline)
    complete=[v for v in versions if len(ids)>=236 and len(dev)>=12 and all(i in table[str(v)] for i in ids+dev)]
    gates={}
    eligible=[]
    for v in complete:
        g=table[str(v)]
        bad=violations(g,incumbent)
        gates[str(v)]=bad
        if not bad:eligible.append(v)
    active=previous if previous in complete else 0
    if eligible:
        active=max(eligible,key=lambda v:(score(table[str(v)]),v==previous,-v))
    elif complete:
        def fallback(v):
            bad=gates[str(v)]
            critical=sum(any(x in item[1] for x in ['pass','edge_hit','post_hit']) for item in bad)
            return [-critical,-len(bad),int(v==previous)]+score(table[str(v)])
        active=max(complete,key=fallback)
    state['active']=active
    latest=str(rows[-1]['version']) if rows else (str(versions[-1]) if versions else (hist[-1] if hist else ''))
    g=table.get(latest,{})
    bad=gates.get(latest,[])
    counts={}
    for item in bad:
        for reason in item[1]:counts[reason]=counts.get(reason,0)+1
    failures=[[i,failure(g[i]),brief(g[i])] for i in ids if i in g and not g[i][0]]
    failures.sort(key=lambda x:x[2][4])
    tight=sorted([i for i in ids if i in g and g[i][0]],key=lambda i:margin(g[i]))
    diffs=[]
    if baseline:
        for i in ids:
            if i not in baseline or i not in g:continue
            a,b=g[i],baseline[i]
            if a[0]!=b[0] or abs(margin(a)-margin(b))>.0001:
                diffs.append([i,brief(b),brief(a)])
        diffs.sort(key=lambda x:margin(g[x[0]])-margin(baseline[x[0]]))
    hist_ok=sum(any(table[v].get(i,[False])[0] for v in hist) for i in ids)
    report={'batch':state['batches'],'latest':latest,'active':active,'eligible':eligible,'complete':complete,'hist_union_ok':hist_ok,'R':stats(g,ids),'D':stats(g,dev),'gate_count':len(bad),'gate_reasons':counts,'gate_examples':bad[:5],'R_fail':failures[:7],'D_fail':[[i,failure(g[i]),brief(g[i])] for i in dev if i in g and not g[i][0]],'R_tight':[[i,brief(g[i])] for i in tight[:5]],'R_changes':diffs[:4],'scores':{str(v):score(table[str(v)]) for v in complete},'archive':{v:stats(table[v],ids) for v in hist},'gate_all':{v:len(b) for v,b in gates.items()},'D_all':{i:brief(g[i]) for i in dev if i in g}}
    return [state,report,int(active)]