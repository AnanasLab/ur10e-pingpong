"""Private paired restitution tests, run from plate150-ppo. Standalone CPU processes only."""
from pathlib import Path
import numpy as np, json, sys, hashlib
import roll150 as r
import winter150 as w
from multiprocessing import Pool

root=Path(__file__).resolve().parent
def snapshot():
    from io import BytesIO
    if not (root/'frozen.npz').exists():
        for i in range(10):
            data=Path('last.npz').read_bytes()
            latest=[json.loads(l) for l in open('metrics.jsonl') if l.endswith('}\n') and '"phase": "train"' in l][-1]
            if data==Path('last.npz').read_bytes() and Path('last.npz').stat().st_mtime<=Path('metrics.jsonl').stat().st_mtime:break
        else:raise ValueError('incomplete snapshot')
        (root/'frozen.npz').write_bytes(data)
        (root/'frozen.json').write_text(json.dumps(dict(update=latest['update'],steps=latest['steps'],sha256=hashlib.sha256(data).hexdigest())))
    print((root/'frozen.json').read_text(),flush=True)
    with np.load(root/'frozen.npz') as z:return dict(z)
orig=w.field
def field(c,x,y):
    base=orig(c,x,y)
    if mode=='base':return base
    if mode=='fixed90':return .90
    if mode=='shift85':return max(.85,base+.5*(.90-c['e']))
    return max(int(mode[-2:])*.01,base)

class Recorder(list):
    def __init__(self,b):
        self.b=b
    def append(self,z):
        b=self.b
        if not len(self):
            R=b.R
            x=b.ball.qpos[:3]-b.racket.qpos[:3]
            v=b.racket.qvel[:3]+np.cross(R@b.racket.qvel[3:],x)
            n=R[:,2]
            before=np.array(z[3:6])
            # Normal speed needed for a vertical 30 cm apex, with current drag.
            goal_v=np.sqrt(9.81*np.expm1(2*b.drag*.30)/b.drag)
            e=z[2]
            need=(goal_v+e*(before@n))/(1+e)
            record.append(dict(time=z[0]-b.base,e=e,in_vz=z[5],rel=z[1],p_vz=v[2],p_vn=v@n,need=need,goal=goal_v,
                               dist=np.linalg.norm((R.T@x)[:2]),n=n.copy().tolist()))
        super().append(z)

class Bench(w.Bench):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.trace=Recorder(self)
    def advance(self):
        self.track_collision=(self.ball.qpos[2]-self.racket.qpos[2]<.085)
        s=super().advance()
        if self.exit_contact is not None:
            e=self.exit_contact
            record[-1].update(e_actual=-e[1]/record[-1]['rel'] if record[-1]['rel']<0 else None,vz_out=e[4],vxy_out=np.linalg.norm(e[2:4]))
            self.trace.clear()
            self.exit_contact=None
        return s
    def close(self):
        global finish
        d=self.R.T@(self.ball.qpos[:3]-self.racket.qpos[:3])
        finish=d.tolist()
        super().close()

def run(job):
    global mode,record,finish
    arm,mode,seed=job
    record=[]
    row=r.rollout((seed,weights[arm],0.,365,True))[-1]
    row.update(arm=arm,mode=mode,contacts=record,finish=finish)
    return row

if __name__=='__main__':
    policy=snapshot()
    rest=dict(policy)
    rest['5.actor.weight']=np.zeros_like(policy['5.actor.weight'])
    rest['5.actor.bias']=np.zeros_like(policy['5.actor.bias'])
    weights=dict(tiny=policy,hold=rest)
    w.field=field
    r.Bench=Bench
    n=int(sys.argv[1])
    with Pool(9) as pool:
        for key in sys.argv[2:]:
            arm,variant=key.split('-')
            path=root/(key+'-'+str(n)+'.jsonl')
            with open(path,'w') as f:
                rows=[]
                for x in pool.imap(run,[(arm,variant,j) for j in range(80000,80000+n)]):
                    rows.append(x);print(json.dumps(x),file=f,flush=True)
            print(key,'hits max first 3band ten',np.mean([x['hits'] for x in rows]),max(x['hits'] for x in rows),np.mean([x['heights'][0] for x in rows if x['heights']]),sum(len(x['heights'])>=3 and all(.25<=z<=.35 for z in x['heights'][:3]) for x in rows),sum(len(x['heights'])>=10 for x in rows),flush=True)

