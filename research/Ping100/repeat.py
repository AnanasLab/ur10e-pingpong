"""First passage under the lower boundary. Each lane is counted only up to its first drop."""
import json, time, hashlib, os
from pathlib import Path
import torch as t, numpy as np
import train, stroke as st, stock, fast
N=100
SEED=914206
B=512

@t.no_grad()
def main():
    st.configure(6,True)
    train.ARCH='tiny'
    t.backends.cuda.matmul.allow_tf32=False
    model=train.net().eval()
    assert hashlib.sha256(Path("best.npz").read_bytes()).hexdigest()=='f26b6dd844df8f0deb91f28776e577cb4aba4d200ecab286bbf8067c4fc561ff'
    with np.load("best.npz") as z:
        model.load_state_dict({k:t.tensor(z[k],device='cuda') for k in z.files})
    # Original 10-return metric for an independent check of the initial segment.
    train.Fast=stock.Fast
    reference=train.validate(model,N,SEED)
    print('stock ge10',reference['ge10'],'stable',reference['stable'],flush=True)
    train.Fast=fast.Fast
    b=train.Batch(N,seed=SEED)
    starts=t.cat([b.env.body,b.env.params,b.env.arm.limit],1).cpu().numpy().tolist()
    assert len(starts)==N
    data=[dict(id=i+1,body=a[:9],params=a[9:-1],acc=a[-1],contact=[],miss=[],maxxy=0.,minpad=10.,maxpad=-10.,fall_s=None) for i,a in enumerate(starts)]
    buf=t.empty((B,2,N,9),device='cuda')
    # Policy inference and the environment use their own CUDA graphs.
    for _ in range(4):model(b.obs)
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g,stream=t.cuda.current_stream()):
        act=model(b.obs)[:,:6]
    tick=0
    t0=time.monotonic()
    while True:
        for i in range(B):
            g.replay()
            b.step(act)
            buf[i].copy_(b.env.trace)
        raw=buf.cpu().numpy().reshape(B*2,N,9)
        for j,r in enumerate(data):
            if r['fall_s'] is not None:continue
            p=raw[:,j,:]
            below=np.flatnonzero(p[:,0]<-.065)
            if len(below):
                p=p[:below[0]+1]
                r['fall_s']=(tick+len(p))*.008
                r['fall_z']=float(p[-1,0])
                r['prev_z']=float(p[-2,0]) if len(p)>1 else r['prior_z']
            assert np.isfinite(p).all()
            r['prior_z']=float(p[-1,0])
            r['maxxy']=max(r['maxxy'],float(p[:,1].max()))
            r['minpad']=min(r['minpad'],float(p[:,2].min()))
            r['maxpad']=max(r['maxpad'],float(p[:,2].max()))
            for idx in np.flatnonzero(p[:,3]):
                shift=96*max(0,1+((tick+int(idx))//2-8000)//6000)
                r['contact'].append([shift+float(p[idx,5]),int(p[idx,4]),float(p[idx,6]),float(p[idx,7])])
            for idx in np.flatnonzero(p[:,8]):r['miss'].append((tick+int(idx)+1)*.008)
        tick+=2*B
        alive=sum(v['fall_s'] is None for v in data)
        if tick<=B*10 or tick%(10*B*2)==0 or not alive:
            print('elapsed',round(time.monotonic()-t0,2),'sim_s',round(tick*.008,2),'alive',alive,'max contacts',max(len(d['contact']) for d in data),flush=True)
        if tick%(10*B*2)==0 or not alive:
            status=[dict(id=r['id'],fall_s=r['fall_s'],n=len(r['contact']),xy=r['maxxy'],e=r['params'][0],
                         v=sum(c[1] for c in r['contact'])) for r in data]
            Path('progress.tmp').write_text(json.dumps(dict(t=tick*.008,runs=status),allow_nan=False))
            os.replace('progress.tmp','progress.json')
        if tick%(50*B*2)==0 or tick==14*B*2:
            import gzip
            with gzip.open('snapshot.tmp','wt',compresslevel=1) as f:json.dump(dict(t=tick*.008,runs=data),f,allow_nan=False)
            os.replace('snapshot.tmp','snapshot.json.gz')
        if not alive:break
        # Standalone reproduction: stop once all 100 first outcomes are resolved.
        if tick%(10*B*2)==0 and all(q['fall_s'] is not None or q['v']>=10000 for q in status):
            break
    results=dict(n=N,seed=SEED,reference=reference,device=t.cuda.get_device_name(),torch=str(t.__version__),runs=data)
    import gzip
    with gzip.open('falls.tmp','wt',compresslevel=1) as f: json.dump(results,f,allow_nan=False)
    os.replace('falls.tmp','falls.json.gz')
    cnt=[sum(c[1] for c in r['contact']) for r in data]
    from limit import extract,save
    save(extract('falls.json.gz'))
    cnt=[min(v,10000) for v in cnt]
    print('fall counts min median mean max',min(cnt),np.median(cnt),np.mean(cnt),max(cnt))
    print('ge10',sum(n>=10 for n in cnt),'maxxy',max(r['maxxy'] for r in data))
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()):main()
