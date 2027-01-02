def update(state, rows):
    hist=state.setdefault('hist',{})
    batch=state.get('batch',0)+1
    state['batch']=batch
    def margin(a):
        return min(a[2],a[1] if a[1] is not None else 999)
    def rank(a):
        return (int(a[0]),margin(a) if a[0] else a[4],a[4] if a[0] else margin(a),-a[3])
    def fmt(a):
        return ('+' if a[0] else '-')+('/'.join([str(a[1]) if a[1] is not None else '_',str(a[2]),str(a[3]),str(a[4])]))
    data=[]
    regress=[]
    gains=[]
    groups={}
    for r in rows:
        key=r['id']
        ver=str(r['version'])
        a=[bool(r['ok']),None if r['post'] is None else round(r['post']*1000),round(r['edge']*1000),round(r['sec'],1),round(r['s'],2),ver]
        h=hist.setdefault(key,[])
        old=max(h,key=rank) if h else None
        g=groups.setdefault(ver,[0,0,0,0,0,0])
        g[1]+=1
        g[0]+=int(a[0])
        if not a[0]:
            if a[1] is not None and a[1]<=1:g[2]+=1
            elif a[2]<=1:g[3]+=1
            else:g[4]+=1
        elif margin(a)<30:g[5]+=1
        if old:
            drop=margin(old)-margin(a)
            if old[0] and (not a[0] or drop>0):
                regress.append((10000*int(not a[0])+drop,key+' '+fmt(a)+'<'+old[5]+' '+fmt(old)))
            elif a[0] and (not old[0] or drop< -10):
                gains.append(key)
        h.append(a)
        data.append((key,a))
    ds=[k+' '+fmt(a) for k,a in data if k.startswith('D')]
    rs=[]
    for k,h in hist.items():
        if not k.startswith('R'):continue
        best=max(h,key=rank)
        cur=h[-1]
        loss=max(0,margin(best)-margin(cur))
        priority=10000*int(best[0] and not cur[0])+3000*int(not cur[0])+min(500,loss)*3-min(300,margin(cur))
        label=k+' '+fmt(cur)
        if best!=cur:label+=' b'+best[5]+':'+str(margin(best))
        rs.append((priority,label))
    rs.sort(reverse=True)
    regress.sort(reverse=True)
    report={'batch':batch,'legend':'+/-post_mm/edge_mm/sec/s; stats=ok,total,postFail,edgeFail,otherFail,okMargin<30; b=bestVersion:margin','stats':groups,'D':ds,'regress':[x[1] for x in regress[:8]],'Rrisk':[x[1] for x in rs[:16]],'gain':gains[:12]}
    return [state,report]