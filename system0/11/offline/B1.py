def update(state, rows):
    db = state.setdefault('db', {})
    seen = state.setdefault('seen', [])
    current = str(rows[0]['version']) if rows else state.get('last', '0')
    for row in rows:
        v = str(row['version'])
        i = str(row['id'])
        if v not in seen:
            seen.append(v)
        group = db.setdefault(v, {})
        p = row['post']
        a = [int(bool(row['ok'])), float(row['edge']), None if p is None else float(p), float(row['sec']), float(row['s']), 1]
        if i in group:
            b = group[i]
            a[0] = min(a[0], b[0])
            a[1] = min(a[1], b[1])
            if b[2] is not None:
                a[2] = b[2] if a[2] is None else min(a[2], b[2])
            a[3] = max(a[3], b[3])
            a[4] = min(a[4], b[4])
            a[5] += b[5]
        group[i] = a
    state['last'] = current
    def margin(a):
        return min(a[1], a[2] if a[2] is not None else 1.0)
    def reason(a):
        if a[1] <= 0:
            return 'E'
        if a[2] is not None and a[2] <= 0:
            return 'P'
        if a[3] >= 35.9:
            return 'T'
        return 'P?' if a[2] is not None and a[2] < a[1] else 'E?'
    def compact(i, a):
        return [i, a[0], round(a[1], 4), None if a[2] is None else round(a[2], 4), round(a[3], 2), round(a[4], 3)]
    def summary(g, prefix):
        ids = [i for i in g if i.startswith(prefix)]
        if not ids:
            return [0, 0]
        good = [g[i] for i in ids if g[i][0]]
        bad = [g[i] for i in ids if not g[i][0]]
        counts = {}
        for a in bad:
            r = reason(a)
            counts[r] = counts.get(r, 0) + 1
        return [len(good), len(ids), counts, round(min([margin(a) for a in good] or [0]), 4), round(sum(a[3] for a in good) / max(1, len(good)), 2), round(sum(a[4] for a in bad) / max(1, len(bad)), 2)]
    archive = {}
    for v in ['H', 'J', 'K']:
        for i, a in db.get(v, {}).items():
            if not i.startswith('R'):
                continue
            if i not in archive or (a[0], margin(a), a[4], -a[3]) > (archive[i][0], margin(archive[i]), archive[i][4], -archive[i][3]):
                archive[i] = a
    base = db.get('0', {})
    required = set(archive) | set(base)
    for v in ['1', '2']:
        required.update(db.get(v, {}))
    def complete(g):
        return sum(i.startswith('R') for i in g) >= 236 and sum(i.startswith('D') for i in g) >= 12 and all(i in g for i in required)
    def regress(a, b):
        if a[0] != b[0]:
            return 'lost' if a[0] < b[0] else ''
        if (a[2] is None) != (b[2] is None):
            return 'post_data'
        if not a[0]:
            if a[4] + 1e-8 < b[4]:
                return 'progress'
            if a[4] > b[4] + 1e-8:
                return ''
        if a[1] + 1e-8 < b[1]:
            return 'edge'
        if b[2] is not None and a[2] + 1e-8 < b[2]:
            return 'post'
        return ''
    def score(g):
        rr = [a for i, a in g.items() if i.startswith('R')]
        dd = [a for i, a in g.items() if i.startswith('D')]
        good = [a for a in rr + dd if a[0]]
        bad = [a for a in rr + dd if not a[0]]
        return [sum(a[0] for a in rr), sum(a[0] for a in dd), round(sum(a[4] for a in bad), 6), round(min([margin(a) for a in good] or [0]), 7), round(sum(min(.08, margin(a)) for a in good), 6), -round(sum(a[3] for a in good), 5)]
    active = 0
    decisions = {}
    for v in ['1', '2']:
        if v not in db:
            continue
        g = db[v]
        if not complete(base) or not complete(g):
            decisions[v] = {'pending': len(required - set(g))}
            continue
        ref = db[str(active)]
        violations = []
        types = {}
        gains = []
        for i in sorted(required):
            a = g[i]
            b = ref[i]
            why = regress(a, b)
            if why:
                types[why] = types.get(why, 0) + 1
                violations.append([i, why, round(a[1]-b[1], 4), None if a[2] is None or b[2] is None else round(a[2]-b[2], 4), round(a[4]-b[4], 3)])
            if a[0] > b[0]:
                gains.append(i)
        accept = not violations and score(g) > score(ref)
        decisions[v] = {'ref': active, 'accept': accept, 'regress': types, 'examples': violations[:6], 'new_ok': gains[:16], 'gain_count': len(gains)}
        if accept:
            active = int(v)
    state['active'] = active
    g = db.get(current, {})
    historical_lost = sorted(i for i in archive if i in g and archive[i][0] > g[i][0])
    historical_lower = sorted(i for i in archive if i in g and archive[i][0] and g[i][0] and margin(g[i]) + 1e-8 < margin(archive[i]))
    failures = sorted([i for i in g if i.startswith('R') and not g[i][0]], key=lambda i: (g[i][4], i))
    danger = sorted([i for i in g if i.startswith('R') and g[i][0]], key=lambda i: margin(g[i]))
    report = {'version': current, 'active': active, 'decision': decisions, 'summary_order': ['ok', 'n', 'fail_types', 'min_safe_m', 'mean_ok_sec', 'mean_fail_s'], 'R': summary(g, 'R'), 'D': summary(g, 'D'), 'archive_best': summary(archive, 'R'), 'archive_lost': [len(historical_lost), historical_lost[:12]], 'archive_lower_margin': len(historical_lower), 'R_fail': [compact(i, g[i]) for i in failures[:12]], 'R_tight': [compact(i, g[i]) for i in danger[:6]], 'D_rows': [compact(i, g[i]) for i in sorted(g) if i.startswith('D')], 'versions': {v: [summary(db[v], 'R'), summary(db[v], 'D')] for v in seen}}
    return [state, report, active]