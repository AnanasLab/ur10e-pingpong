"""Recompute episode and paired summaries from saved runs."""
import csv, numpy as np
from pathlib import Path
from collections import defaultdict
p=Path('runs')
def load(name):return dict(np.load(p/(name+'.npz')))
ref=dict(np.load('held.npz'));cfg=dict(np.load('matched.npz'))
ids=ref['ids'];ix=np.flatnonzero(ref['count']<10)
assert len(ix)==11
for k in ['ids','count','band']:np.testing.assert_array_equal(ref[k],load('base')[k])
events=defaultdict(list)
for r in csv.DictReader(open(p/'base.csv')):
    events[int(r['id'])].append({k:float(v) for k,v in r.items()})
a=cfg['params'];delta=a[:,14]-a[:,12]
def rates(name,idx,n):
    vals=load(name)
    np.testing.assert_array_equal(vals['ids'],np.repeat(ids[idx],n))
    return (vals['count'].reshape(len(idx),n)<10).sum(1)
repeat,dc,vc,bc=[rates(n,ix,100) for n in ['repeat','rep_diff','rep_vzero','rep_both']]
head='id,returns,release_height_cm,vxy_mm_s,vx_mm_s,vy_mm_s,grip_tilt_deg,restitution,command_lag_ms,bias_y_left_px,bias_y_right_px,right_minus_left_px,miss_beyond_radius_mm,dx_mm,dy_mm,crossing_timing_error_ms,repeated_failures_of_100,equal_y_bias_failures_of_100,zero_vxy_failures_of_100,both_failures_of_100'
rows=[]
for j,i in enumerate(ix):
    key=ids[i]
    last=events[key][-1]
    assert last['flags']==1 and last['rho_mm']>=75 and len(events[key])==ref['count'][i]+2
    rows.append([key,int(ref['count'][i]),*map(lambda x:round(float(x),3),[ref['height'][i]*100,ref['vxy'][i]*1e3,*list(cfg['state'][i,0,9:11]*1e3),cfg['grip'][i,6],a[i,0],a[i,5]*1000,a[i,12],a[i,14],delta[i],last['rho_mm']-75,last['dx_mm'],last['dy_mm'],last['plan_delta_ms']]),repeat[j],dc[j],vc[j],bc[j]])
with open('episodes.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(head.split(','));w.writerows(rows)
with open('controls.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['variant','failures_400','original_losses_recovered','new_losses'])
    for k in ['base','diff','bias','clock','oracle','vzero','spin','cmd70','tangent','reverse']:
        lost=load(k)['count']<10
        w.writerow([k,int(lost.sum()),int((~lost[ix]).sum()),int(lost.sum()-lost[ix].sum())])
with open('pairs.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['variant','failures_2000','recovered','new_losses','affected_starts_of_400'])
    before=load('all_nom')['count']<10
    for k in ['nom','diff','vzero','both']:
        name='all_'+k
        lost=load(name)['count']<10
        total=rates(name,np.arange(400),5)
        w.writerow([k,int(lost.sum()),int((before&~lost).sum()),int((~before&lost).sum()),int((total>0).sum())])
print(Path('pairs.csv').read_text())
print('median beyond edge (mm)',np.median([r[12] for r in rows]))
print('id, losses out of 100, equal Y bias, no horizontal speed, both')
for r in rows:print(r[0],*r[-4:])
