def update(state, rows):
    db=state.setdefault('db',{})
    batches=state.setdefault('batches',{})
    current=''
    for row in rows:
        v=str(row['version'])
        current=v
        i=str(row['id'])
        tab=db.setdefault(v,{})
        p=row['post']
        a=[int(bool(row['ok'])),None if p is None else float(p),float(row['edge']),float(row['sec']),float(row['s']),1]
        if i in tab:
            b=tab[i]
            a[0]=min(a[0],b[0])
            if b[1] is not None:
                a[1]=b[1] if a[1] is None else min(a[1],b[1])
            a[2]=min(a[2],b[2])
            a[3]=max(a[3],b[3])
            a[4]=min(a[4],b[4])
            a[5]=b[5]+1
        tab[i]=a
    if current:
        batches[current]=batches.get(current,0)+1
    def grade(x,limits):
        if x is None:
            return len(limits)
        return sum(1 for t in limits if x>=t)
    def safety(a):
        return [a[0],grade(a[1],[0.001,0.01,0.02,0.035,0.05]),grade(a[2],[0.001,0.012,0.025,0.045,0.065])]
    def margin(a):
        return min(a[2],a[1] if a[1] is not None else 1.0)
    def short(a):
        return [a[0],None if a[1] is None else round(a[1],4),round(a[2],4),round(a[3],2),round(a[4],3)]
    def stats(tab,ids):
        aa=[tab[i] for i in ids if i in tab]
        ok=[a for a in aa if a[0]]
        mm=sorted(margin(a) for a in ok)
        pp=[a[1] for a in ok if a[1] is not None]
        ee=[a[2] for a in ok]
        return [len(aa),len(ok),round(min(pp),4) if pp else None,round(min(ee),4) if ee else None,round(mm[len(mm)//10],4) if mm else None,round(max(a[3] for a in ok),2) if ok else None]
    history={}
    for v in ['H','J','K']:
        for i,a in db.get(v,{}).items():
            if not i.startswith('R'):
                continue
            g=safety(a)
            if i not in history or g[0]>history[i][0]:
                history[i]=g
            elif g[0]==history[i][0]:
                history[i]=[max(x,y) for x,y in zip(history[i],g)]
    base=db.get('0',{})
    rids=sorted(i for i in base if i.startswith('R'))
    dids=sorted(i for i in base if i.startswith('D'))
    complete=len(rids)>=236 and len(dids)>=12 and all(i in base for i in history)
    def deficits(tab,ref):
        bad=[]
        for i,g in ref.items():
            if i not in tab:
                bad.append([i,1,5,5])
                continue
            a=tab[i]
            h=safety(a)
            if h[0]>g[0]:
                continue
            d=[max(0,x-y) for x,y in zip(g,h)]
            if not g[0]:
                d=[0,0,0]
            if sum(d):
                bad.append([i]+d)
        return sorted(bad,key=lambda z:(-z[1],-z[2]-z[3],z[0]))
    baseline={i:safety(base[i]) for i in rids}
    report={'batch':current,'n':len(rows),'active':0,'stats_fields':['tested','ok','post_min','edge_min','margin_p10','max_sec'],'versions':{}}
    for v in ['H','J','K','0','1','2']:
        if v not in db:
            continue
        tab=db[v]
        rr=sorted(i for i in tab if i.startswith('R'))
        dd=sorted(i for i in tab if i.startswith('D'))
        report['versions'][v]={'R':stats(tab,rr),'D':stats(tab,dd)}
    active=0
    best=None
    rankings={}
    for v in ['0','1','2']:
        if v not in db:
            continue
        tab=db[v]
        full=complete and all(i in tab for i in rids+dids)
        reg=deficits(tab,baseline)
        debt=deficits(tab,history)
        lost=sum(z[1] for z in reg)
        debtfail=sum(z[1] for z in debt)
        debtsum=sum(z[2]+z[3] for z in debt)
        eligible=full and not reg
        info={'eligible':eligible,'reg':[lost,len(reg)],'history':[debtfail,len(debt),debtsum]}
        report['versions'][v].update(info)
        if not full:
            continue
        ra=[tab[i] for i in rids]
        da=[tab[i] for i in dids]
        successes=[a for a in da if a[0]]
        dm=sorted(margin(a) for a in successes)
        rm=sorted(margin(a) for a in ra if a[0])
        score=[sum(a[0] for a in ra),-debtfail,-len(debt),-debtsum,len(successes),sum(min(8.0,a[4]) for a in da if not a[0]),min(0.05,dm[0]) if dm else -1.0,sum(min(0.05,x) for x in dm),min(0.05,rm[0]) if rm else -1.0,-max([a[3] for a in successes] or [36.0]),-int(v)]
        rankings[v]=[round(x,5) for x in score]
        if eligible and (best is None or score>best):
            best=score
            active=int(v)
    report['active']=active
    state['active']=active
    state['rankings']=rankings
    tab=db.get(current,{})
    rr=sorted(i for i in tab if i.startswith('R'))
    dd=sorted(i for i in tab if i.startswith('D'))
    if current in ['0','1','2']:
        reg=deficits(tab,baseline)
        report['reg_examples']=[[z[0],z[1:],short(base[z[0]]),short(tab[z[0]]) if z[0] in tab else None] for z in reg[:7]]
        report['history_gaps']=deficits(tab,history)[:8]
    failures=sorted((i for i in rr if not tab[i][0]),key=lambda i:tab[i][4])
    report['R_fail']=[[i,short(tab[i])] for i in failures[:10]]
    tight=sorted((i for i in rr if tab[i][0]),key=lambda i:margin(tab[i]))
    report['R_tight']=[[i,short(tab[i])] for i in tight[:6]]
    report['D']=[[i,short(tab[i])] for i in dd]
    report['R_no_post']=stats(tab,[i for i in rr if tab[i][1] is None])
    report['R_post']=stats(tab,[i for i in rr if tab[i][1] is not None])
    report['historical_ids']=len(history)
    report['repeat_count']=sum(a[5]-1 for a in tab.values())
    return [state,report,active]