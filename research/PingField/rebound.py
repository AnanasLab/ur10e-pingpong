"""Offline only. Run with bash localbench rebound.py from PingField."""
import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import median
from math import sqrt, expm1, log1p

def scenario(args):
    from bench import run
    e, still, n = args
    rows = [run(s, short=False, fixed_e=e, stationary=still, ticks=800) for s in range(n)]
    return dict(e=e, still=still, rows=rows)

def metrics(g):
    rows=g["rows"]
    def mm(i,k):
        xs = [r["hits"][i][k]*1000 for r in rows if len(r["hits"])>i]
        return round(median(xs),1) if xs else None
    def end(r):
        return any(b["t"]-a["t"]<.2 for a,b in zip(r['hits'],r['hits'][1:]))
    def held(r):
        # Peaks 6-10 measured relative to moving blade, only complete consecutive arcs.
        h=r['hits']
        return len(h)>=11 and all(b['t']-a['t']>=.2 for a,b in zip(h[:10],h[1:11])) and all(.25<=b['apex']<=.35 for b in h[6:11])
    return dict(e=g["e"] or "speed", still=g['still'], n=len(rows),
        mean_full=round(sum(r['nfull'] for r in rows)/len(rows),2),
        five=sum(r['nfull']>=5 for r in rows),
        ten=sum(r['nfull']>=10 for r in rows), held=sum(held(r) for r in rows),
        first_mm=mm(1,'apex'),second_mm=mm(2,'apex'),fifth_mm=mm(5,'apex'),
        first_active_speed_mm_s=mm(1,'up'), short_arc=sum(map(end,rows)),
        reasons=dict(Counter(r['reason'] for r in rows)))

def compare():
    import bench
    assert bench.run(4,False,profile="const")==bench.run(4,False,fixed_e=.729)
    grid=[(e,still,64) for still in (False,True) for e in (None,.729,.85,.90,.95,.975)]
    groups=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for g in pool.map(scenario,grid):
            groups.append(g)
            print(metrics(g),flush=True)
    for a,b in zip(groups[:6],groups[6:]):
        assert all(r['hits'][:1]==s['hits'][:1] for r,s in zip(a['rows'],b['rows']))
    Path('rebound_trials.json').write_text(json.dumps(groups))
    Path('rebound_metrics.json').write_text(json.dumps(list(map(metrics,groups)),indent=2))
if __name__=='__main__':
    compare()
