"""Side by side comparison on identical held out MuJoCo starts."""
import json,statistics as st,math
from pathlib import Path
def read(n):
    return [json.loads(x) for x in open(n) if x.endswith('}\n')]
def ten(r):
    return len(r["heights"])>=10
def band(r):
    return ten(r) and all(.25<=x<=.35 for x in r["heights"])
def delta(rows,base,f):
    return [sum(f(r) and not f(b) for b,r in zip(base,rows)),sum(f(b) and not f(r) for b,r in zip(base,rows))]
def calc(k):
    prefix=k+'.full944000'
    if not Path(prefix+'.json').exists():return None
    r=read(prefix+'.jsonl')
    assert len(r)==100 and [a['seed'] for a in r]==list(range(944000,944100))
    assert all((u['seed'],u['mount'])==(v['seed'],v['mount']) for u,v in zip(r,base))
    a=json.loads(Path(prefix+'.json').read_text())
    assert a["ten"]==sum(map(ten,r)) and a["band"]==sum(map(band,r))
    return dict(name=k,**{j:round(a[j],3) for j in ('apex_mean','ten','band','good','load','first','v','hold','blocked')},
     force=round(st.median(x['load_rms'][1] for x in r),3),
     rmsjerk=round(st.median(math.sqrt(x['motion'][4]) for x in r),1),
     ten_gain_loss_vs60=delta(r,base,ten),band_gain_loss_vs60=delta(r,base,band),
     dropped_before_two=sum(len(x['heights'])<2 for x in r),
     too_low=sum(ten(x) and min(x['heights'])<.25 for x in r),too_high=sum(ten(x) and max(x['heights'])>.35 for x in r),
     first_out=sum(ten(x) and not (.25<=x['heights'][0]<=.35) for x in r),
     after_first=sum(ten(x) and all(.25<=h<=.35 for h in x["heights"][1:]) for x in r))
base=read('checkB.full944000.jsonl')
for k in ('checkB','g2057best','c2057best','g2057last'):
    res=calc(k)
    if res:print(json.dumps(res))

