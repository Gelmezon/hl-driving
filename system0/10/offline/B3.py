def update(state, rows):
    hist=state.setdefault('hist',{})
    batch=state.get('batch',0)+1
    state['batch']=batch
    def mm(x):
        return None if x is None else int(round(x*1000))
    def pack(r):
        return [int(r['ok']),mm(r['post']),mm(r['edge']),int(round(r['sec']*10)),int(round(r['s']*100))]
    def fmt(a):
        return ('+' if a[0] else '-')+('/'.join(str(v) if v is not None else '_' for v in a[1:]))
    def margin(a):
        return min(a[2],a[1] if a[1] is not None else 9999)
    def best(seq):
        good=[a for a in seq if a[0]]
        if not good:return None
        p=[a[1] for a in good if a[1] is not None]
        return [1,max(p) if p else None,max(a[2] for a in good),min(a[3] for a in good),max(a[4] for a in good)]
    def delta(a,b):
        if b is None:return [0,0]
        return [a[1]-b[1] if a[1] is not None and b[1] is not None else 0,a[2]-b[2]]
    def ds(d):
        return str(d[0])+','+str(d[1])
    out=[]
    risks=[]
    dev=[]
    groups={}
    for r in rows:
        k=str(r['id'])
        v=str(r['version'])
        a=pack(r)
        h=hist.setdefault(k,[])
        previous=best([t[1] for t in h])
        base=next((t[1] for t in h if t[0]=='0'),None)
        d=delta(a,previous)
        b=delta(a,base)
        h.append([v,a,batch])
        group=('R' if k.startswith('R') else 'D')+v+('P' if a[1] is not None else 'N')
        g=groups.setdefault(group,[0,0,0,0,0,9999,0])
        g[0]+=1
        g[1]+=a[0]
        g[2]+=int(previous is not None and not a[0])
        g[3]+=int(previous is not None and min(d)<0)
        g[4]+=int(previous is not None and min(d)<-10)
        g[5]=min(g[5],margin(a))
        g[6]=max(g[6],a[3])
        line=k+' '+fmt(a)
        if previous is not None:line+=' h'+ds(d)
        if base is not None and base!=previous:line+=' z'+ds(b)
        if k.startswith('D'):
            dev.append(line)
        else:
            priority=(int(not a[0] and previous is not None),int(not a[0]),max(0,-min(d)),max(0,40-margin(a)),-margin(a))
            risks.append((priority,line))
    out.append('B'+str(batch)+' +/-post_mm/edge_mm/sec10/s_cm h=deltaBest z=delta0; groups total,ok,lost,drop,drop>10,min,maxT')
    for k in sorted(groups):out.append(k+' '+','.join(str(n) for n in groups[k]))
    out.extend(dev)
    risks.sort(reverse=True)
    for _,line in risks:
        if sum(len(t)+1 for t in out)+len(line)>1840:break
        out.append(line)
    if batch>=3:
        watch=[]
        for k,h in hist.items():
            if not k.startswith('R'):continue
            old=best([t[1] for t in h if t[0] in ['H','J','0']])
            a=h[-1][1]
            d=delta(a,old)
            score=(int(not a[0] and old is not None),int(not a[0]),max(0,-min(d))+max(0,35-margin(a)),-margin(a))
            watch.append((score,k+'='+fmt(a)+'@'+h[-1][0]))
        watch.sort(reverse=True)
        out.append('Rwatch '+ ' '.join(t[1] for t in watch[:14]))
    return [state,'\n'.join(out)[:2380]]