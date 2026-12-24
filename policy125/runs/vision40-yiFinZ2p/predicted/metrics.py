"""Top-1 per class, confidence 0.25 fixed before evaluation. No optimization on test."""
import json,sys,csv
import numpy as np,cv2 as cv
from pathlib import Path
ZERO=np.array(json.loads(Path('arm.json').read_text())['zero'])
VIEWS=json.loads(Path('views.json').read_text())
KEYS=['wrist','left','right']
def quant(a):
    if not len(a):return None
    return dict(n=len(a),p50=float(np.median(a)),p90=float(np.percentile(a,90)),p95=float(np.percentile(a,95)))
def estimate(d):
    s=d['stats']
    xyz=d['ball']+ZERO
    eyes=d['cams'][:,:,:3,3]
    mat=d['cams'][:,:,:3,:3]
    rays=[];err=[]
    for j,l in enumerate(VIEWS):
        K=np.array(l['K']);D=np.array(l['D']);R=mat[:,j]
        uv=np.ascontiguousarray(s[:,j,6:8],dtype=float)
        c=cv.undistortPoints(uv[:,None,:],K,D).reshape(-1,2)
        b=np.einsum('nij,nj->ni',R,np.c_[c,np.ones(len(s))])
        rays.append(b/np.linalg.norm(b,axis=1,keepdims=True))
        v=np.einsum('nji,nj->ni',R,xyz-eyes[:,j])
        u=cv.projectPoints(v,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        err.append(np.linalg.norm(uv-u,axis=1))
    b=np.stack(rays,1)
    use=(s[:,:,2]>=.25)&(s[:,:,8]==0)
    A=(np.eye(3)-b[:,:,:,None]*b[:,:,None,:])*use[:,:,None,None]
    H=A.sum(1)
    p=(A@eyes[:,:,:,None]).sum(1)
    # No GT filtering of contributing rays. 0.01 eigenvalue allows a well separated pair.
    ok=(use.sum(1)>=2)&(np.linalg.eigvalsh(H)[:,0]>.01)
    loc=np.full_like(xyz,np.nan)
    loc[ok]=np.linalg.solve(H[ok],p[ok])[:,:,0]
    distance=np.linalg.norm(loc-xyz,axis=1)*1e3
    return np.stack(err,axis=1),distance,loc
def main(folder):
    d=dict(np.load(folder/'results.npz'));s=d['stats']
    err,dist,points=estimate(d)
    def atr(mask):
        a=s[mask]; truth=a[:,0]>0; detected=a[:,2]>=.25; hit=a[:,4]>0
        valid=(a[:,1]==0)&hit
        return dict(n=len(a),visible=int(truth.sum()),tp=int(hit.sum()),fp=int(detected.sum()-hit.sum()),fn=int(truth.sum()-hit.sum()),
            precision=hit.sum()/max(1,detected.sum()),recall=hit.sum()/max(1,truth.sum()),center_px=quant(err[mask][valid]),
            ball_mask_iou=float(a[truth,5].mean()),rubber_mask_iou=float(a[:,10].mean()),rubber_missed=int((a[:,9]<.25).sum()),
            edge_partials=int((truth&(a[:,1]>0)).sum()),absent=int((~truth).sum()),absent_fp=int((~truth&detected).sum()))
    out={}
    for group in ['val','test','stress','arcs']:
        m=d['part']==group
        if not m.any():continue
        X=np.broadcast_to(m[:,None],s.shape[:2])
        a=out[group]=dict(all=atr(X))
        for j,key in enumerate(KEYS):a[key]=atr(X&(np.arange(3)==j))
        for j,key in enumerate(['red','black']):a[key]=atr(X&(d['side'][:,None]==j))
        ok=m&(~d['empty'])&np.isfinite(dist)
        # Denominator includes out-of-view ball states. "Possible" is descriptive, not used to choose views.
        possible=m&(((s[:,:,0]==1)&(s[:,:,1]==0)).sum(1)>=2)
        a['3d']=dict(nonempty=int((m&~d['empty']).sum()),two_full=int(possible.sum()),paired=int(ok.sum()),
                      mm=quant(dist[ok]),within5=int((ok&(dist<=5)).sum()),over10=int((ok&(dist>10)).sum()))
        a['false_pairs_no_ball']=int((m&d['empty']&np.isfinite(dist)).sum())
        print(group,a['all'],a['3d'],flush=True)
    (folder/'scores.json').write_text(json.dumps(out,indent=2))
    with (folder/'diagnostic.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','frame','split','time_s','red_up','empty','actual_x','actual_y','actual_z','x','y','z','mm','confidence_w','confidence_l','confidence_r','iou_w','iou_l','iou_r'])
        for i in np.flatnonzero(np.isin(d['part'],['test','stress','arcs'])):
            w.writerow([d['ids'][i],d['frame'][i],d['part'][i],d['at'][i],1-d['side'][i],int(d['empty'][i]),*(['']*3 if d['empty'][i] else d['ball'][i]),*(points[i]-ZERO if np.isfinite(dist[i]) else ['']*3),dist[i] if np.isfinite(dist[i]) and not d['empty'][i] else '',*s[i,:,2],*s[i,:,10]])
if __name__=='__main__':main(Path(sys.argv[1]))
