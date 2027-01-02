def update(state, rows):
    if not state:
        state={'data':{},'active':0,'history':{},'r':{},'d':{},'round':0}
    data=state['data']
    hist=state['history']
    state['round']+=1
    def level(x):
        if x is None:
            return 6
        return sum(1 for t in (0,.005,.012,.022,.035,.055) if x>t)
    def pack(r):
        p=r['post']
        return [int(r['ok']),None if p is None else round(float(p),6),round(float(r['edge']),6),round(float(r['sec']),4),round(float(r['s']),4),1]
    def minimum(a,b):
        if a is None:return b
        if b is None:return a
        return min(a,b)
    def merge(a,b):
        return [min(a[0],b[0]),minimum(a[1],b[1]),min(a[2],b[2]),max(a[3],b[3]),min(a[4],b[4]),a[5]+b[5]]
    def safety(a):
        return [a[0],level(a[1]),level(a[2]),min(80,int(max(0,a[4])*10)) if not a[0] else 80]
    def margin(a):
        return min(a[2],a[1] if a[1] is not None else 1)
    def reason(a):
        if a[0]:return 'ok'
        if a[1] is not None and a[1]<=0:return 'post'
        if a[2]<=0:return 'edge'
        if a[3]>=35.9:return 'time'
        if a[1] is not None and a[1]<a[2]:return 'post?'
        return 'edge?'
    def compact(a):
        return [a[0],None if a[1] is None else round(a[1],4),round(a[2],4),round(a[3],2),round(a[4],2)]
    def summary(tab,ids):
        values=[tab[i] for i in ids if i in tab]
        failures={}
        for a in values:
            if not a[0]:
                k=reason(a)
                failures[k]=failures.get(k,0)+1
        good=[a for a in values if a[0]]
        return {'n':len(values),'ok':len(good),'fail':failures,'tight':sum(1 for a in good if margin(a)<.012),'min':round(min([margin(a) for a in good] or [0]),4),'maxSec':round(max([a[3] for a in good] or [0]),2)}
    batch=''
    for r in rows:
        v=str(r['version'])
        batch=v
        i=str(r['id'])
        if i.startswith('R'):state['r'][i]=1
        elif i.startswith('D'):state['d'][i]=1
        tab=data.setdefault(v,{})
        a=pack(r)
        tab[i]=merge(tab[i],a) if i in tab else a
    R=sorted(state['r'])
    D=sorted(state['d'])
    allids=R+D
    hist.clear()
    for v in ('H','J','K'):
        for i,a in data.get(v,{}).items():
            if not i.startswith('R'):continue
            q=safety(a)
            if i not in hist:hist[i]=q
            else:hist[i]=[max(x,y) for x,y in zip(hist[i],q)]
    def complete(tab):
        return len(R)>=236 and len(D)>=12 and all(i in tab for i in allids)
    def regress(a,b,i):
        x=safety(a)
        y=safety(b)
        h=hist.get(i,[0,0,0,0])
        if x[0]<y[0]:return 'lost'
        if x[0]>y[0]:return ''
        if not x[0]:
            if x[3]+1<y[3]:return 'earlier'
            if x[3]>y[3]+1:return ''
        for j,name in ((1,'post'),(2,'edge')):
            if j==1 and (a[j] is None or b[j] is None):continue
            if x[j]<y[j] and (y[j]<=5 or x[j]<5 or x[j]<min(y[j],h[j])):return name
            if b[j]<.012 and a[j]+.0005<b[j]:return name+'Near'
        if x[0] and a[3]>35.5 and a[3]>b[3]+.25:return 'deadline'
        return ''
    def score(tab):
        vals=[tab[i] for i in allids]
        restored=sum(1 for i in R if tab[i][0] and hist.get(i,[0])[0])
        passed=sum(a[0] for a in vals)
        dev=sum(tab[i][0] for i in D)
        progress=sum(min(8,max(0,a[4])) for a in vals if not a[0])
        risk=sum(max(0,.035-margin(a)) for a in vals if a[0])
        reserve=sum(min(.06,margin(a)) for a in vals if a[0])
        time=sum(a[3] for a in vals if a[0])
        return [passed,restored,dev,round(progress,2),-round(risk,4),round(reserve,4),-round(time,2)]
    def compare(tab,base):
        bad=[]
        gains=[]
        losses=[]
        for i in allids:
            if i not in tab or i not in base:continue
            a,b=tab[i],base[i]
            why=regress(a,b,i)
            if why:bad.append([i,why,compact(b),compact(a)])
            if a[0]>b[0]:gains.append(i)
            if a[0]<b[0]:losses.append(i)
        bad.sort(key=lambda z:(z[1]!='lost',not z[0].startswith('R'),z[0]))
        return bad,gains,losses
    old=state['active']
    active=0
    decisions={}
    base0=data.get('0',{})
    if complete(base0):
        for n in (1,2):
            tab=data.get(str(n),{})
            if not complete(tab):continue
            base=data[str(active)]
            bad,gains,losses=compare(tab,base)
            guard,unused,unused2=compare(tab,base0)
            protected=[z for z in guard if z[0].startswith('R')]
            blocks=bad+[z for z in protected if z not in bad]
            better=score(tab)>score(base)
            decisions[str(n)]={'vs':active,'block':len(blocks),'gain':len(gains),'lost':len(losses),'better':better,'examples':blocks[:5]}
            if not blocks and better:active=n
    state['active']=active
    tab=data.get(batch,{})
    failed=[i for i in allids if i in tab and not tab[i][0]]
    failed.sort(key=lambda i:(not i.startswith('D'),-int(hist.get(i,[0])[0]),tab[i][4],i))
    tight=[i for i in allids if i in tab and tab[i][0] and margin(tab[i])<.022]
    tight.sort(key=lambda i:margin(tab[i]))
    groups={}
    for i in failed:
        a=tab[i]
        name=reason(a)+'/'+str(int(max(0,a[4])))+'m'
        groups[name]=groups.get(name,0)+1
    report={'batch':batch,'active':active,'previous':old,'R':summary(tab,R),'D':summary(tab,D),'historyPassed':sum(q[0] for q in hist.values()),'historicalLoss':[i for i in R if i in tab and not tab[i][0] and hist.get(i,[0])[0]][:25],'decision':decisions,'failureBins':groups,'failures':[[i,reason(tab[i]),compact(tab[i])] for i in failed[:18]],'tight':[[i,compact(tab[i])] for i in tight[:8]],'versions':{v:[summary(t,R),summary(t,D)] for v,t in data.items()},'dev':{i:compact(tab[i]) for i in D if i in tab}}
    return [state,report,active]