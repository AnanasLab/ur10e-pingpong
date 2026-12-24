"""Open-loop replay to the nominal second contact. No hardware interface."""
import json,sys
from pathlib import Path
import numpy as np, torch as t
sys.path.insert(0,str(Path('../PingRestitution/raised').resolve()))
import arm,stroke
t.set_num_threads(1)
stroke.configure(6,True)
rows=[json.loads(s) for s in open('shadow.jsonl')]
out=[]
for m in json.load(open('metrics.json')):
 end=m['second']['time']-.07
 first=next(i for i,r in enumerate(rows) if r['launch'] and r['t']>m['first']['time'])
 cmds=[r for r in rows[first:] if r['end']<=end and 'cmd' in r]
 assert sum(r['launch'] for r in cmds)==1
 a=arm.Arm(9,'cpu')
 a.limit[:]=t.tensor([4.5,5.25,6.]*3)[:,None]
 lag=t.tensor([.054,.070,.086]).repeat_interleave(3)[:,None]
 F=a.fk(a.q);ref=a.fk(a.planq)
 p=F[0].clone()
 trace=[]
 for j,now in enumerate(np.arange(cmds[0]['end'],end,arm.D)):
    r=next(rr for rr in reversed(cmds) if rr['end']<=now)
    v=t.tensor(r['cmd'])[None].expand(9,-1)
    F,ref=a.advance(F,ref,v,t.full((9,1),j*arm.D),lag)
    step=arm.mv(F[2],a.dq)
    vel=step[:,:3]+t.cross(step[:,3:],F[4],dim=1)
    trace.append(t.cat([(F[0]-p)*1000,vel.norm(dim=1,keepdim=True)],1).numpy())
 tr=np.stack(trace)
 result=dict(min_x_mm=tr[:,:,0].min(0).tolist(),peak_tcp_mps=tr[:,:,3].max(0).tolist(),final_position_mm=tr[-1,:,:3].tolist())
 print('min X',np.round(np.percentile(result['min_x_mm'],[0,50,100]),1),'peak TCP',np.round(np.percentile(result['peak_tcp_mps'],[0,50,100]),3))
 out.append(result)
Path('playback.json').write_text(json.dumps(out,indent=2))
