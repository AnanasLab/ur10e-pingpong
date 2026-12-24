from pathlib import Path
import numpy as np,sys,json
root=Path(__file__).parent
sys.path.insert(0,str(Path.cwd()))
from roll_min25 import apex_reward
def read(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.endswith('}')]
s=json.loads((root/'selected.json').read_text())
val=[v for v in read(root/'history.jsonl') if v["phase"]=="validation"]
assert s["ten_ge25"]==val[0]["ten_ge25"] and abs(s["ret"]-val[0]["ret"])<1e-4
for prev in [None,.18,.25,.6]:
 a=np.array([apex_reward(i/1000,prev) for i in range(1001)])
 assert np.all(np.diff(a[:251])>=0) and np.ptp(a[250:])==0 and a[249]<a[250]
print("25 cm plateau passed, first and consecutive",apex_reward(.25,None),apex_reward(.25,.25))
r=read(root/'start.full944000.jsonl');e=read(root/'early.full944000.jsonl')
old=read(root.parent/'plate150-cuda-7872686'/'g2057best.full944000.jsonl')
assert len(r)==len(e)==len(old)==100
assert all(x['seed']==y['seed']==z['seed'] and x['mount']==y['mount']==z['mount'] and x['heights']==z['heights'] for x,y,z in zip(r,e,old))
for a in [r,e]:
 h=[x["heights"] for x in a]
 print('ten/GE25/oldband',sum(len(q)==10 for q in h),sum(len(q)==10 and min(q)>=.25 for q in h),sum(len(q)==10 and min(q)>=.25 and max(q)<=.35 for q in h))
 print('median[cm] of all / first / 2..10 / min of complete, #above35',*[round(np.median(v)*100,2) for v in [[z for q in h for z in q],[q[0] for q in h if q],[z for q in h for z in q[1:]],[min(q) for q in h if len(q)==10]]],sum(z>.35 for q in h for z in q))
print('same neutral, heldout conditions and initial heights confirmed')

