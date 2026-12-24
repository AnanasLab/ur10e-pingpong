"""Static calibration. Only masks of the exposed rubber surface at the indexed joint pose."""
from pathlib import Path
import numpy as np,cv2 as cv,json,sys,os
cv.setNumThreads(1)
angles=np.arange(32)*2*np.pi/32
axes=np.stack([np.cos(angles),np.sin(angles)])
def feature(mask,origin):
    # Centre, area, 2nd/3rd central moments and centred support along 32 directions.
    a=np.asarray(mask,dtype=np.float64)
    y,x=np.nonzero(a>.05)
    if len(x)<100:return np.full(42,np.nan)
    weights=a[y,x];area=weights.sum()
    xx,yy=np.sum(x*weights)/area,np.sum(y*weights)/area
    u=(x-xx)/36;v=(y-yy)/16
    f=[float(xx+origin[0]),float(yy+origin[1]),np.log(area)]
    for w in (u*u,u*v,v*v,u**3,u*u*v,u*v*v,v**3):f.append(np.sum(w*weights)/area)
    points=cv.convexHull(np.int32(np.c_[x,y])).reshape(-1,2).astype(float)
    return np.r_[f,((points-[xx,yy])@axes).max(0)]
def target(g):
    x,y,z=g[3:6]
    s=np.hypot(x,y)
    tilt=np.arctan2(s,z)/max(1.e-9,s)
    return np.r_[np.rad2deg(np.array([x,y])*tilt),np.asarray(g[:3])*1000]
def normal(y):
    v=np.radians(y[:,:2]); a=np.linalg.norm(v,axis=1,keepdims=True)
    return np.column_stack((v*np.sinc(a/np.pi),np.cos(a)))
def errors(y,p):
    ang=np.rad2deg(np.arccos((normal(y)*normal(p)).sum(1).clip(-1,1)))
    dist=np.linalg.norm(y[:,2:5]-p[:,2:5],axis=1)
    return ang,dist
def score(y,p):
    good=np.isfinite(p).all(1)
    a,d=errors(y[good],p[good])
    return dict(n=len(p),valid=int(good.sum()),mae_deg=float(a.mean()),p50=float(np.median(a)),p90=float(np.percentile(a,90)),p95=float(np.percentile(a,95)),le05=int((a<=.5).sum()),le1=int((a<=1).sum()),mm50=float(np.median(d)),mm90=float(np.percentile(d,90)))
def expand(x,q):
    # Second order terms only on low order moments.
    if not q:return x
    a=x.reshape(len(x),-1,42)[:,:,:6].reshape(len(x),-1)
    i,j=np.triu_indices(a.shape[1])
    return np.c_[x,a[:,i]*a[:,j]]
def fit(x,y,reg,q):
    good=np.isfinite(x).all(1)
    x=x[good];y=y[good]
    mu=x.mean(0);scale=x.std(0).clip(min=.0001)
    a=expand(((x-mu)/scale).clip(-5,5),q)
    c=a.mean(0);a-=c
    return dict(mu=mu,scale=scale,center=c,base=y.mean(0),quad=q,coef=np.linalg.solve(a.T@a+reg*np.eye(a.shape[1]),a.T@(y-y.mean(0))))
def predict(x,m):
    a=expand(((x-m['mu'])/m['scale']).clip(-5,5),m['quad'])
    return (a-m['center'])@m['coef']+m['base']
def optimize(x,y,tr,va):
    best=np.inf
    for q in (False,True):
        for reg in (.01,.1,1,10,50,200,800):
            model=fit(x[tr],y[tr],reg,q)
            a,d=errors(y[va],predict(x[va],model))
            loss=np.nanmean(a)+.15*np.nanmean(d)
            if loss<best:best=loss;winner=model;param=[q,reg]
    return winner,param
def frames():
    records=[]
    for path in sorted(Path().glob('synth-*.jsonl')):
        for s in path.read_text().splitlines():
            if not s.endswith('}'):continue
            r=json.loads(s)
            if r['empty'] and r['frame']==0:records.append(r)
    return sorted(records,key=lambda r:r['id'])
def oracle():
    rows=frames()
    x=[];y=[];s=[];ids=[];side=[]
    for r in rows:
        v=[]
        for j,view in enumerate(r['views']):
            m=cv.imread(f"data/masks/{r['split']}/{r['key']}_{j}.png",0)
            v.append(feature(m==2,view[:2]))
        a=np.stack(v)
        # The oracle undoes the integer nearest-neighbour warp only; predicted masks never see these values.
        b=a.copy()
        b[:,:2]-=np.rint(np.array(r['views'])[:,5:7])
        x.append([b,a]); y.append(target(r['grip']));s.append(r['split']);ids.append(r['id']);side.append(r['side'])
    X=np.stack(x);Y=np.stack(y);part=np.array(s);ids=np.array(ids)
    print('static',len(Y),np.unique(part,return_counts=True),flush=True)
    tr=part=='train';va=part=='val';te=part=='test'
    if te.sum()<300:
        tr=ids<950;va=(ids>=950)&(ids<1080);te=(ids>=1080)&(ids<1500)
        assert te.sum()>120
    else:assert te.sum()==400
    np.savez_compressed('ground.npz',X=X,Y=Y,part=part,ids=ids,side=side)
    out={}
    for mode in (0,1):
        for v,name in [([0],'wrist'),([1,2],'pair'),([0,1,2],'triple')]:
            xx=X[:,mode][:,v].reshape(len(X),-1)
            model,param=optimize(xx,Y,tr,va)
            pred=predict(xx,model)
            result=score(Y[te],pred[te]);nonzero=te&(np.linalg.norm(Y[:,:2],axis=1)>.0001)
            out[str(mode)+name]=dict(all=result,tilted=score(Y[nonzero],pred[nonzero]),settings=param)
            print(mode,name,param,result,'tilted',out[str(mode)+name]['tilted'],flush=True)
    Path('ideal.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':oracle()
