"""Check a contact-by-contact export and prepare compact tabular output."""
from pathlib import Path
from collections import Counter
import csv,gzip,json,sys,os
import numpy as np

def write(path,rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summarize(r):
    p=r['params']; b=r['body']
    c=np.array(r['contact'],dtype='float64').reshape(-1,4)
    n=r['n']; stop=r['status']
    assert len(b)==9 and len(p)==18 and np.isfinite(c).all()
    assert np.all(c[:,3]<.07501) and np.all(np.diff(c[:,0])>0)
    assert np.all(c[:,1]==c[:,1].astype(bool)) and c[:,1].sum()==n
    ok=c[:,1]==1
    if len(c):
        assert not ok[0]
        dt=np.diff(c[:,0])
        assert (dt[ok[1:]]>=.2-2e-5).all() and (dt[~ok[1:]]<=.2+2e-5).all()
        assert c[-1,0]<=r['end_s']+.00005
    if stop=='fall':
        assert -.065>r['fall_z'] and -.065<=r['prev_z'] and n<10000
    else:assert stop=='limit' and n==10000 and ok[-1]
    valid=c[ok]; h=valid[:,2]*100
    stable=(h>=25)&(h<=35)
    mode='limit' if stop=='limit' else ('miss' if r['miss'] else 'no_miss')
    xy=np.linalg.norm(b[:2])*1000;vxy=np.linalg.norm(b[3:5])*1000
    return dict(id=r['id'],bounces=n,outcome=mode,elapsed_s=r['end_s'],contact_count=len(c),short_contacts=max(len(c)-n-1,0),
        e_center=p[0],friction=p[2],drag_per_m=p[1],edge_loss=p[3],tangential=p[4],acc_rad_s2=r['acc'],
        z0_cm=b[2]*100,xy0_mm=xy,vxy0_mm_s=vxy,vz0_mm_s=b[5]*1e3,spin_rad_s=np.linalg.norm(b[6:]),
        x0_mm=b[0]*1e3,y0_mm=b[1]*1e3,vx0_mm_s=b[3]*1e3,vy0_mm_s=b[4]*1e3,
        wx_rad_s=b[6],wy_rad_s=b[7],wz_rad_s=b[8],
        cmd_base_ms=round(p[5]*1e3),wrist_base_ms=p[6]*1000,left_base_ms=p[7]*1000,right_base_ms=p[8]*1000,
        wrist_du=p[9],wrist_dv=p[10],left_du=p[11],left_dv=p[12],right_du=p[13],right_dv=p[14],
        wrist_clock_ms=p[15]*1e3,left_clock_ms=p[16]*1e3,right_clock_ms=p[17]*1e3,
        first_hit_mm=c[0,3]*1e3 if len(c) else None,last_hit_mm=c[-1,3]*1e3 if len(c) else None,
        first_peak_cm=h[0] if n else None,last_full_peak_cm=h[-1] if n else None,
        median_peak_cm=float(np.median(h)) if n else None,
        median_last50_cm=float(np.median(h[-50:])) if n else None,
        n_apex_25_35=int(stable.sum()),strict10=int(n>=10 and stable[5:10].all()),
        fall_z_mm=r['fall_z']*1000 if stop=='fall' else None,
        t10_s=valid[9,0] if n>=10 else None,t1000_s=valid[999,0] if n>=1000 else None)

def main():
    with gzip.open('runs.json.gz','rt') as f:d=json.load(f)
    assert d['n']==100 and d['seed']==914206 and d['limit']==10000
    r=d['runs']
    rows=list(map(summarize,r))
    assert [x['id'] for x in rows]==list(range(1,101))
    for k in ('e_center','acc_rad_s2','friction','z0_cm','vxy0_mm_s','spin_rad_s'):
        assert len({x[k] for x in rows})==100
    assert sum(x['bounces']>=10 for x in rows)==98 and sum(x['strict10'] for x in rows)==87
    failed=sorted((x for x in rows if x['outcome']!='limit'),key=lambda x:(x['bounces'],x['id']))
    write('series.csv',rows)
    write('falls.csv',failed)
    freq=Counter(x['bounces'] for x in rows)
    survival=[]
    at_risk=100
    for k in range(10001):
        survival.append(dict(completed=k,reached=at_risk,dropped_at_k=freq[k] if k<10000 else 0,at_limit=freq[k] if k==10000 else 0))
        at_risk-=freq[k]
    assert at_risk==0 and sum(v['reached'] for v in survival[1:])==sum(x['bounces'] for x in rows)
    write('survival.csv',survival)
    limits=[0,1,10,28,100,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000]
    print('reached',[(k,survival[k]['reached']) for k in limits])
    print('failures',[(x['id'],x['bounces'],round(x['e_center'],4),x['outcome']) for x in failed])
    for lo,hi in [(.75,.82),(.82,.90),(.90,.98),(.75,.98)]:
        group=[x for x in rows if lo<=x['e_center']<hi]
        print(lo,hi,len(group),Counter(x['outcome'] for x in group),
              'mean capped',np.mean([x['bounces'] for x in group]),'median capped',np.median([x['bounces'] for x in group]))
    print('total',sum(x['bounces'] for x in rows),'in target',sum(x['n_apex_25_35'] for x in rows),
          'time',sum(x['elapsed_s'] for x in rows),'min,max 10k',np.percentile([x['elapsed_s'] for x in rows if x['outcome']=='limit'],[0,50,100]) if len(failed)<100 else None)
    Path("series.json").write_text(json.dumps(rows,allow_nan=False,separators=(',',':')))
    if Path('counter.json').exists():
        db=json.load(open('counter.json'))
        for a in db:
            if a['scenario']=='baseline':
                assert a['time_contact']==[y[0] for y in r[a['id']-1]['contact']]
            a.pop('time_contact')
            a['miss_mm']=a['miss_mm'][0] if a['miss_mm'] else None
        write('replay.csv',db)

if __name__=='__main__':main()
