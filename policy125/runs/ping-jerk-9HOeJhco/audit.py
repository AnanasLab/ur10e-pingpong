"""Only after a run, match camera timestamps to full poses for independent scoring."""
import csv,json,sys,torch as t,numpy as np
from camera import Cameras
from arm import Arm
from matrix import G
def stats(x):return np.percentile(x,[10,50,90,99]).round(3).tolist()
def audit(name):
    trace=np.load(name+'-trace.npz')
    score=np.load(name+'.npz')
    lab=json.load(open(name+'-lab.json'))
    rows=np.loadtxt(name+'-detections.csv',skiprows=1,delimiter=',').reshape(-1,3,7)
    assert np.all(rows[:,:,2]==np.arange(3)[None])
    assert (rows[:,:,:2]==rows[:,0:1,:2]).all()
    ids=rows[:,0,0].astype(int)
    i=np.rint(rows[:,0,1]/.008).astype(int)-1
    assert np.all(np.abs((i+1)*.008-rows[:,0,1])<1e-6)
    with t.no_grad():
        tr=[trace[str(j)] for j in np.unique(ids)]
        X=np.vstack(tr)
        idx=np.concatenate([np.where(ids==j)[0][i[ids==j]<len(tr[k])] for k,j in enumerate(np.unique(ids))])
        Z=np.vstack([q[i[ids==j][i[ids==j]<len(q)]] for q,j in zip(tr,np.unique(ids))])
        assert np.allclose(Z[:,38],rows[idx,0,1],atol=1e-6)
        cam=Cameras('cpu')
        arm=Arm(G,'cpu')
        F=arm.fk(t.tensor(Z[:,:6],dtype=t.float32))
        T=t.cat([F[3][:,None],cam.T[None,1:,:3].expand(len(Z),-1,-1,-1)],1)
        uv=t.tensor(rows[idx,:,3:5],dtype=t.float32)
        ok=t.tensor(rows[idx,:,6]>0)
        packet=cam.pair(uv,ok,T,t.zeros_like(ok,dtype=t.float32),t.zeros_like(ok,dtype=t.float32))
        valid=t.isfinite(packet[:,4])
        gt=Z[:,6:9]-[.1,-1.03,.16]
        error=(packet[:,:3].numpy()-gt)[valid.numpy()]*1000.
        distance=np.linalg.norm(error,axis=1)
    c=score['hits'][3,:,0]
    assert len(lab)==len(c)==24 and np.array_equal(score['initial'],np.load('lab3.npz')['initial'])
    if c.min()==c.max()==score['heights'].shape[-1]-1:
        assert all(r['contacts']==c[0]+1 for r in lab.values())
    result=dict(triplets=len(rows),detected=rows[:,:,6].sum(0).astype(int).tolist(),
        views_available=np.bincount(rows[:,:,6].sum(1).astype(int),minlength=4).tolist(),
        triplets_with_trace=len(Z),triangulated=int(valid.sum()),
        position_error_mm_p10_p50_p90_p99=stats(distance),
        abs_z_error_mm_p10_p50_p90_p99=stats(abs(error[:,2])),
        trace_end_s=float(X[:,38].max()),ticks=sum(r['ticks'] for r in lab.values()),
        blocked=sum(r['blocked'] for r in lab.values()),contacts=sum(r['contacts'] for r in lab.values()))
    print(result)
    with open(name+'-audit.json','w') as f:json.dump(result,f,indent=2)
if __name__=='__main__':audit(sys.argv[1])
