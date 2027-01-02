def update(state, rows):
    hist=state.setdefault('hist',{})
    batch=state.get('batch',0)+1
    state['batch']=batch
    def mm(x):
        return None if x is None else round(x*1000)
    def margin(a):
        return min(a[2],a[1] if a[1] is not None else 9999)
    def rank(a):
        return (int(a[0]),margin(a) if a[0] else a[4],-a[3])
    def reason(a):
        if a[0]: return 'O'
        if a[1] is not None and a[1]<=1 and a[1]<=a[2]: return 'P'
        if a[2]<=1: return 'E'
        if a[3]>=35.9: return 'T'
        return 'P' if a[1] is not None and a[1]<a[2] else 'E'
    def fmt(i,a):
        return i+reason(a)+':'+('/'.join(str(x) if x is not None else '-' for x in a[1:]))
    stats={}
    details=[]
    regress=[]
    gains=[]
    for r in rows:
        i=r['id']
        v=str(r['version'])
        a=[bool(r['ok']),mm(r['post']),mm(r['edge']),round(r['sec'],2),round(r['s'],2)]
        h=hist.setdefault(i,[])
        old=max((z[1] for z in h),key=rank,default=None)
        st=stats.setdefault(v,[0,0,0,0,0,0,0])
        st[0]+=1
        st[1]+=int(a[0])
        if not a[0]: st[{'P':2,'E':3,'T':4}[reason(a)]]+=1
        if a[0] and margin(a)<25: st[5]+=1
        if a[0] and a[3]>32: st[6]+=1
        if old is not None:
            if old[0]:
                drops=[old[j]-a[j] for j in (1,2) if old[j] is not None and a[j] is not None]
                loss=max(drops+[0])
                if not a[0] or loss>0:
                    regress.append((int(not a[0]),loss,i+':'+str(old[1])+'/'+str(old[2])+'>'+reason(a)+str(a[1])+'/'+str(a[2])))
            elif a[0]: gains.append(i)
        h.append([v,a,batch])
        details.append((i,a))
    risks=[]
    failures=[]
    recovered=[]
    for i,h in hist.items():
        if not i.startswith('R'): continue
        best=max((z[1] for z in h),key=rank)
        a=h[-1][1]
        if not a[0]:
            failures.append((int(best[0]),a[4],fmt(i,a)))
        elif a[1] is not None:
            risks.append((margin(a),fmt(i,a)))
        if best[0] and not a[0]: recovered.append(i)
    report={'batch':batch,'stats_n_ok_P_E_T_tight25_slow32':stats,'units':'id O成功/P柱/E界/T超时:柱mm/界mm/秒/米'}
    if batch>=4:
        report['D']=' '.join(fmt(i,a) for i,a in details if i.startswith('D'))
        report['R']=' '.join(fmt(i,a) for i,a in details if i.startswith('R'))
    report['regress_n']=len(regress)
    report['regress']=' '.join(x[2] for x in sorted(regress,reverse=True)[:10])
    report['gain']=' '.join(gains[:20])
    report['lost']=' '.join(sorted(recovered)[:24])
    report['Rfail']=' '.join(x[2] for x in sorted(failures,reverse=True)[:(16 if batch<4 else 8)])
    report['Rtight']=' '.join(x[1] for x in sorted(risks)[:(15 if batch<4 else 8)])
    if batch<4:
        no_post=sorted((a[2],fmt(i,a)) for i,a in details if a[1] is None and a[0])
        report['plain']=' '.join(x[1] for x in no_post[:5])
    return [state,report]