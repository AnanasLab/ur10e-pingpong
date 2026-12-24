"""Attribution with frozen weights. Evaluation only, no patch of training files."""
import numpy as np,json
from pathlib import Path
import multiprocessing as mp,sys
import roll150 as w
from roll150 import episode, mounts, Q, FACE
from player150 import Player
J45=Path('../../ping-j45-2JTfy1e9')
prior=np.load(J45/'b1.0-wrist-trial-j9u64-571194-100.npz')['initial']
dst=Path(sys.argv[1])
weights={}
for tag in ('post','later','baseline231'):
 with np.load(dst/(tag+'.npz')) as file:weights[tag]=[file[k] for k in file.files]
src=Path('roll150.py').read_text().split('def rollout(job):')[1].split('if __name__')[0]
src=src.replace("    b=Bench(c,",'''    kind=variant
    if kind.startswith("lab"):
        initial=prior[seed-91320].astype(float)
        c.update(xy=initial[:2].tolist(),height=float(initial[2]-.02),velocity=initial[3:6].tolist(),spin=initial[6:9].tolist(),drag=.1117)
        if kind in ["lab78","lab85"]:
            c.update(e=.78 if kind=="lab78" else .85, field=np.zeros((5,5)),mu=initial[11])
    if kind in ["xy","small","center","narrow"]:
        c.update(xy=(np.asarray(c['xy'])*(.0096/.033)).tolist())
    if kind in ["vxy","small","center","narrow"]:
        c.update(velocity=[v*.70 if i<2 else v for i,v in enumerate(c['velocity'])])
    if kind in ["h","small","center","narrow"]:
        c.update(height=.42+.06*(c["height"]-.30)/.28)
    if kind in ["center","nomount","lab78","lab85","labzero"]:
        c.update(deg=[0.,0.,0.],offset_mm=[0.,0.,0.])
        mount=dict(seed=-1,goal=Q)
    if kind in ["fixed","center"]:
        c.update(e=.85,field=np.zeros((5,5)),drag=.1117)
    if kind in ["clean","narrow"]:
        c.update(spin=[0.,0.,0.])
    b=Bench(c,''')
src=src.replace("        player=Player(neutral)",'''        player=Player(neutral)
        pre=None; first_xy=None; laterals=[]; exits=[];tilts=[];projected=[]; speedout=[]''')
src=src.replace("                if len(b.impacts)>hitno:",'''                if len(b.impacts)>hitno:
                    laterals.append((b.R.T@(b.ball.qpos[:3]-b.racket.qpos[:3]))[:2].tolist())
                    tilts.append(float(np.degrees(np.arccos(b.R[2,2]))))
                    if first is None:pre=float(b.R[2,1])
''')
src=src.replace("                    vz=b.ball.qvel[2]",'''                    vz=b.ball.qvel[2]
                    speedout.append(list(b.ball.qvel[:3]))''')
src=src.replace("        row=dict(","        row=dict(laterals=laterals,tilts=tilts,speedout=speedout,e=float(c['e']),dropxy=c['xy'],")
from winport import Legacy,Plant,evaltiny,st
local=dict(w.__dict__,prior=prior,Player=Legacy,Bench=Plant,forward=lambda x,z:evaltiny(x,z)[0])
weights['tiny']=dict(np.load(dst/'j9u64.npz'))
weights['tiny85']=weights['tiny']
src=src.replace('player=Player(neutral)','player=Player(neutral,b)')
exec('def measure(job,variant):'+src,local)
def run(t):
 seed,kind,tag,mode=t
 st.NOMINAL_E=.85 if tag=='tiny85' else .78
 row=local['measure']((seed,weights[tag],0.,365,True),kind)[-1]
 row.update(kind=kind,tag=tag,mode=mode)
 return row
if __name__=='__main__':
 keys=[s.split(',') for s in sys.argv[2:]]
 with mp.Pool(7) as p,(dst/'winport.jsonl').open('a') as f:
  for row in p.imap(run,[(91320+i,k,v,m) for k,v,m in keys for i in range(24 if k.startswith('lab') else 60)]):
    print(json.dumps(row,default=float),file=f,flush=True)

