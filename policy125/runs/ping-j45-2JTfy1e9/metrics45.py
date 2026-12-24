"""Metrics for full-multibody wrist simulations. Compare on matched initial states."""
from pathlib import Path
import numpy as np,json,csv,sys
from audit_smooth import compare
ref='../ping-jerk-9HOeJhco/'
tags=['old6','old9','old12','j6u64','j9u64','j12u64']
def file(tag,b,seed,cap):
    return f'b{b}-wrist-trial-{tag}-{seed}-{cap}'
def eq(path1,path2):
    with np.load(path1+'.npz') as x,np.load(path2+'.npz') as y:
        return all(np.array_equal(x[k],y[k]) for k in x)
def measure(path):
    v=np.load(path+'.npz')
    n=v['hits'][3,:,0]
    h=v['heights'][3]
    assert not v['alive'][3].any()
    lim=h.shape[1]-1
    stable=(n>=lim)&(abs(h[:,6:]-.30)<=.05).all(1)
    meta=json.loads(Path(path+'-lab.json').read_text())
    log=json.loads(Path(path+'.json').read_text())
    acc=float(log['settings'].get('J45',6))
    with np.load(path+'-support.npz') as f:
        a=np.concatenate([np.abs(np.diff(f[k][:,22:28],n=2,axis=0))/.008**2 for k in f])
        vel=[]
        for i,k in enumerate(sorted(f.files,key=int)):
            if n[i]>=10:
                s=f[k];ix=np.flatnonzero(s[:,21]>0)
                vel.append(s[ix[5:10]-1,8].mean())
    assert np.all(a.max(0)<np.array([6,6,6,acc,acc,6])+.0001)
    row=dict(path=path,cap=lim,acc=acc,n=len(n),finished=int(sum(n>=lim)),stable=int(stable.sum()),median=float(np.median(n)),mean=round(float(n.mean()),3),h10=round(float(100*np.median(h[n>=10,10])),2) if vel else None,vz=round(float(np.median(vel)),4) if vel else None,J4=round(float(a[:,3].max()),4),J5=round(float(a[:,4].max()),4),sat=int(v['loads'][3,:,6].sum()),blocked=sum(x['blocked'] for x in meta.values()),unpinched=sum(x['ticks']-x['pinched'] for x in meta.values()))
    return row,v['initial'],stable,n
def csvout(dest,rows):
    with open(dest+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def group(paths):
    init=None
    for path in paths:
        row,x,ok,n=measure(path)
        if init is None:init=x
        assert np.array_equal(x,init)
        yield row,ok,n
def final():
    out=[]
    for b in [1.,.9,.8]:
        assert eq(file('old6',b,642100,20),ref+file('both120',b,642100,20))
        assert eq(file('old9',b,642100,20),file('old12',b,642100,20))
        out.extend(r for r,_,_ in group([file(t,b,642100,20) for t in tags]))
    compare([file(t,1.,642100,20) for t in tags[:-2]+['j12u64','j9u64']],'nominal')
    for b in [1.,.9]:
        paths=[ref+file('both120',b,571194,100)]+[file(t,b,571194,100) for t in (['old9'] if b==.9 else [])+['j6u64','j9u64']]
        out.extend(r for r,_,_ in group(paths))
        if b==1.:compare(paths,'long')
    rgb=[ref+'rgb-wrist-both120-601572','rgb-wrist-j9u64-601572']
    compare(rgb,'rgb')
    out.extend(r for r,_,_ in group(rgb))
    edge=[]
    for seed in [642100,761901,761902,761903,761904]:
        paths=[file(t,.85,seed,20) for t in ['old6','old9','j6u64','j9u64']]
        rows=list(group(paths));out.extend(r for r,_,_ in rows)
        edge.append(np.stack([np.stack([ok,n>=20]) for _,ok,n in rows]))
    a=np.concatenate(edge,axis=-1)
    print('0.85 stable/finished',a.sum(-1))
    for k,j in [(0,1),(2,3),(0,3)]:
        print('0.85 gains/losses',k,j,(~a[k]&a[j]).sum(-1),(a[k]&~a[j]).sum(-1))
    np.savez_compressed('edge.npz',results=a)
    out.extend(r for r,_,_ in group(['slew-'+str(z)+'-'+str(n) for z in (6.4,8.) for n in (6,9,12)]+[file('j9u64',.8,642100,20)] ) if r['path'].startswith('slew-'))
    csvout('results45',out)
    gpu=[]
    for s,b in [('field',1.),('field',.9),('field',.85),('field',.8),('random',1.)]:
        base=None
        for tag in ['old6','old9','j6u64','j9u64','j12u64']:
            with np.load(f'hold-{s}-{b}-{tag}.npz') as f:
                if base is None:base=f['initial']
                assert np.array_equal(base,f['initial'])
                x=f['x']; assert not x[:,4].any()
                ok=(abs(x[:,21:36]-.30)<=.05).all(1)&(x[:,0]>=20)
                gpu.append(dict(mode=s,wn=b,model=tag,n=len(x),finished=(x[:,0]>=20).sum(),stable=ok.sum(),median=np.median(x[:,0])))
    csvout('gpu45',gpu)
if __name__=='__main__':final()
