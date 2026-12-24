"""Recompute from raw rollouts. Count early failures as failures for every success fraction."""
from pathlib import Path
import csv, json, numpy as np
from audit_smooth import compare
start='hfirm32'
proposed='both120'
arms=[start,'ctrl40','jerk40','dr40','both40','both80','both160','ctrl120','jerk120','dr120',proposed]
paired=[start,'ctrl120','jerk120','dr120',proposed]
data=[]
def record(engine,group,name,n,c,h):
    assert h.shape==(len(c),n+1)
    ok=c>=n
    good=ok & (np.abs(h[:,6:n+1]-.30)<=.05).all(1)
    data.append(dict(engine=engine,condition=group,model=name,n=len(c),cap=n,
        finished=int(ok.sum()),in_range=int(good.sum()),med_count=float(np.median(c)),
        mean_count=round(float(np.mean(c)),2),med_h10_cm=round(float(np.median(h[c>=10,10])*100),2) if (c>=10).any() else None))
def suite(group,files,n,engine='Lab'):
    initial=None
    for model,file in files.items():
        with np.load(file+'.npz') as results:
            if initial is None:initial=results['initial']
            assert np.array_equal(initial,results['initial']),file
            if engine=='GPU':
                x=results['x']
                assert not x[:,4].any()
                record(engine,group,model,n,x[:,0],x[:,15:])
            else:
                assert not results['alive'][3].any()
                record(engine,group,model,n,results['hits'][3,:,0],results['heights'][3])
def summary():
    for b in [1.,.9,.8]:
        suite(str(b),{m:f'b{b}-wrist-trial-{m}-642100-20' for m in arms},20)
        suite(str(b),{m:f'hold-field-{b}-{m}' for m in arms},20,'GPU')
    suite('grip/contact',{m:f'hold-random-1.0-{m}' for m in arms},20,'GPU')
    for b in [1.,.9]:
        suite(str(b),{m:f'b{b}-wrist-trial-{m}-571194-100' for m in (start,proposed)},100)
    spread={m:'spread-'+m for m in paired}
    assert len(set(Path(x+'-drives.csv').read_bytes() for x in spread.values()))==1
    suite('mixed',spread,20)
    rgb={start:'../ping-smooth-r0IMdef3/rgb-wrist-hfirm32-601572',proposed:'rgb-wrist-both120-601572'}
    suite('rgb',rgb,10)
    with open('trials.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    compare([f'b1.0-wrist-trial-{m}-642100-20' for m in arms],'nominal')
    compare([f'b1.0-wrist-trial-{m}-571194-100' for m in (start,proposed)],'long')
    compare(list(rgb.values()),'rgb')
if __name__=='__main__':summary()
