"""Train on observations from Sorbonne flights. No simulator states enter the regressors."""
from task import *
from sorbonne_control.environment import due
import csv
def unit(u):return u/np.linalg.norm(u,axis=-1,keepdims=True)
def dot(a,b):return np.sum(a*b,axis=-1,keepdims=True)
def ray_pair(A,x,B,y):
    d=B-A;c=dot(x,y)
    t=(dot(d,x)-c*dot(d,y))/(1-c*c)
    return (A+t*x+B+(t*c-dot(d,y))*y)/2
def geometry(a):
    steps=np.array([due(i,60) for i in range(1,28)])
    # Robot moves on a known common vertical stroke for the first rally.
    # Recover wrist pose from the recorded joint observation, not from the ball.
    q=a[0,steps,13:19]
    assert np.max(abs(a[:,steps,13:19]-q))<1e-10
    cams=[cameras(ctrl.poses(ctrl.target(z,.0285))) for z in q]
    wrist=np.array([x['wrist'] for x in cams])
    T=cams[0]['left'];K=np.array(RIG['left']['K'])
    return steps,wrist,T,K
def observe(a,g,seed):
    rng=np.random.default_rng(seed)
    steps,wrist,T,K=g
    t=steps*.008
    # Optical measurements use the apparent direction and angular diameter.
    b=a[:,steps,1:4]+P;A=wrist[None,:,:3,3];R=wrist[:,:3,:3]
    v=b-A;s=np.linalg.norm(v,axis=2,keepdims=True)
    focal=217.
    # Residual center jitter and diameter error after one-point calibration.
    ray=unit(unit(v)+np.einsum('tij,ntj->nti',R[:,:,:2],rng.normal(0,.38,(*s.shape[:2],2))/focal))
    rad=.02/s+(rng.normal(0,.31,s.shape)+rng.normal(0,.15,(len(a),1,1)))/(2*focal)
    one=A+ray*(.02/rad)-P
    B=T[:3,3];r=T[:3,:3]
    dc=(b-B)@r;proj=dc@K.T;uv=proj[:,:,:2]/proj[:,:,2:]
    radius=K[0,0]*.022/dc[:,:,2:]
    inview=np.all((uv>radius)&(uv<np.array([1280,800])-radius),axis=2)
    uv+=rng.normal(0,.7,uv.shape)
    y=unit(np.concatenate([uv,np.ones_like(s)],axis=2)@np.linalg.inv(K.T)@r.T)
    both=ray_pair(A,ray,B,y)-P
    # 15 Hz aligned exposures. Allow any of 4 clock phases.
    side=(np.arange(len(steps))[None,:]%4==rng.integers(0,4,(len(a),1)))&inview
    # Detect the first ascending frame in noisy wrist estimates.
    first=np.argmax(np.diff(one[:,:,2],axis=1)>.006,axis=1)+1
    assert first.min()>=4 and first.max()<=13
    return t,one,both,side,first,inview
def sample(obs,truth,n,mode):
    t,one,both,side,first,inview=obs
    i=np.arange(len(first))[:,None];j=first[:,None]+np.arange(n)
    z=one[i,j]
    mask=side[i,j].copy()
    if mode=='early':mask&=(z[:,:,2]<.070)
    if mode=='mono':mask[:]=False
    pts=np.where(mask[:,:,None],both[i,j],z)
    clock=t[j]
    arrival=clock[:,-1]
    tau=clock-arrival[:,None]
    # Features are observed coordinates, timestamps and side measurement flags.
    X=np.concatenate([pts,z,tau[:,:,None],mask[:,:,None]],axis=2).reshape(len(pts),-1)
    # Ground truth only used as a label.
    Y=np.c_[truth[:,1,1:3]*1000,(truth[:,1,0]-arrival)*1000]
    def line(x,w):
        mu=np.sum(tau*w,axis=1)/w.sum(1)
        b=np.sum(w*(tau-mu[:,None])*x,axis=1)/np.sum(w*(tau-mu[:,None])**2,axis=1)
        return (x*w).sum(1)/w.sum(1)-b*mu,b
    x,vx=line(pts[:,:,0],np.ones_like(tau))
    y,vy=line(pts[:,:,1],np.where(mask,32.,1.))
    h,vz=line(pts[:,:,2]+4.905*tau*tau,np.ones_like(tau))
    flight=(vz+np.sqrt(np.maximum(0,vz*vz+19.62*(h-.022))))/9.81
    pred=np.c_[x+flight*vx,y+flight*vy,flight]*1000
    return X,Y,pred,mask.sum(1),arrival-truth[:,0,0]
def train(x,y,seed=129):
    xm=x.mean(0);xs=np.maximum(x.std(0),1.e-6);ym=y.mean(0);ys=y.std(0)
    x=(x-xm)/xs;y=(y-ym)/ys
    rng=np.random.default_rng(seed)
    w=[rng.normal(size=(x.shape[1],48))/np.sqrt(x.shape[1]),np.zeros(48),rng.normal(size=(48,3))*.08,np.zeros(3)]
    m=[np.zeros_like(a) for a in w];v=[a.copy() for a in m]
    step=0
    for epoch in range(68):
        lr=.003 if epoch<48 else .0008
        for ind in np.array_split(rng.permutation(len(x)),max(1,len(x)//128)):
            b=x[ind]
            h=np.tanh(b@w[0]+w[1]);g=(h@w[2]+w[3]-y[ind])/len(ind)
            d=(g@w[2].T)*(1-h*h)
            step+=1
            for k,a in enumerate([b.T@d,d.sum(0),h.T@g,g.sum(0)]):
                m[k]=.9*m[k]+.1*a;v[k]=.999*v[k]+.001*a*a
                w[k]-=lr*np.sqrt(1-.999**step)/(1-.9**step)*m[k]/(np.sqrt(v[k])+1e-8)
    return xm,xs,ym,ys,*w
def predict(x,weights):
    xm,xs,ym,ys,A,b,B,c=weights
    if x.ndim==1:
        h=np.tanh(np.einsum("i,ij->j",(x-xm)/xs,A)+b)
        return (np.einsum("i,ij->j",h,B)+c)*ys+ym
    hidden=np.tanh(np.einsum("ni,ij->nj",(x-xm)/xs,A)+b)
    out=(np.einsum("ni,ij->nj",hidden,B)+c)*ys+ym
    if not np.isfinite(out).all():
        raise FloatingPointError('non-finite network result')
    return out
def metrics(p,y):
    e=abs(p-y);r=np.linalg.norm(e[:,:2],axis=1)
    return np.round([*np.percentile(r,[50,95]),*np.percentile(e[:,2],[50,95]),np.mean((r<=10)&(e[:,2]<=10)),np.median(e[:,0]),np.median(e[:,1])],4)
if __name__=='__main__':
    d=np.load('flights.npz');a=d['a'];ev=d['ev']
    N=18*64;assert d['idx'][N-1,0]<d['idx'][N,0]
    g=geometry(a);S=[observe(a,g,3420+i) for i in range(5)]
    print('in view',S[0][-1].mean())
    saved={}
    with open('forecast.csv','w') as f:
        wr=csv.writer(f);wr.writerow('frames mode method test side_count_mean after_ms left_after_80ms xy50_mm xy95_mm t50_ms t95_ms within10 x50_mm y50_mm'.split())
        for n in [4,6,8]:
            for mode in ['mono','early','full']:
                batch=[sample(s,ev,n,mode) for s in S]
                x,y,base,k,age=[v[N:] for v in batch[0]]
                xt,yt=[np.vstack([row[i][:N] for row in batch[1:]]) for i in (0,1)]
                weights=train(xt,yt)
                net=predict(x,weights)
                hold=np.c_[x[:,8*(n-1):8*(n-1)+2]*1000,np.full(len(x),np.mean(yt[:,2]))]
                tag=f'{mode}_{n}'
                np.savez('net_'+tag+'.npz',*weights)
                saved[tag]=np.c_[y,net,base,hold,k,age]
                for method,p in [('hold',hold),('ballistic',base),('mlp',net)]:
                    m=metrics(p,y)
                    wr.writerow([n,mode,method,len(y),round(k.mean(),3),round(age.mean()*1e3,1),round(np.median(y[:,2])-80,1),*m])
                    print(n,mode,method,'pairs',round(k.mean(),2),'time',round(age.mean()*1e3,2),m,flush=True)
    np.savez_compressed('predictions.npz',**saved)
