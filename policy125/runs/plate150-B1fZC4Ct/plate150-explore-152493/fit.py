"""Fit direct joint actor weights from paired simulator perturbations on training starts.
No reference controller or demonstration labels. Never consulted by the deployed policy."""
import json,sys,numpy as np,time
from pathlib import Path
from multiprocessing import Pool
from cached import rollout

W='5.actor.weight';B='5.actor.bias'
def adjust(z,d):
    p=dict(z);p[B]=(z[B]+d[:,0]).astype('f')
    p[W]=z[W].copy();p[W][:,146:153]+=d[:,1:]
    return p
def simulate(k,p,H=42):
    x,_,_,r=rollout((k,p,0.,H,False))
    if not r['outgoing']:return None
    vz,vx,vy,vp=r['outgoing'][0]
    px,py,dx,dy,i=r['xyz'][0]
    u=x[:int(max(1,i-4)),308:313].mean(axis=0)
    # First launch speed and next horizontal intercept, current impact off-centre.
    y=np.r_[(vz-2.47)/.32,(vx+px*1.6)/.095,(vy+py*1.6)/.095,dx/.06,dy/.06]
    return y,u,np.array(r['load_rms']),vp
def perturb(job):
    k,p,iteration=job
    base=simulate(k,p)
    if base is None or base[0][0]<-4:return None
    y,u,loads,vp=base
    D=np.zeros((5,6,8))
    # Paired differences in each joint. A nearly constant forecast per flight
    # enables the affine-feedback columns to reuse the intercept derivative.
    for j in range(6):
        for slot in [0,1,2]:
            d=np.zeros((6,8))
            h=.006 if slot==0 else .015
            d[j,slot]=h
            high=simulate(k,adjust(p,d))
            low=simulate(k,adjust(p,-d))
            if high is not None and low is not None:
                D[:,j,slot]=(high[0]-low[0])/(2*h)
        D[:,j,3:]=D[:,j,0:1]*u[None,:]
    return y,D,loads,vp
def trial(job):
    k,models=job
    return [rollout((k,p,0.,365,False))[-1] for p in models]
def summary(rows):
    z=[x['heights'] for x in rows]
    outs=np.array([x['outgoing'][0] for x in rows if x['outgoing']])
    return dict(n=len(z),hits=np.mean(list(map(len,z))),ten=sum(len(x)>=10 for x in z),band=sum(len(x)>=10 and all(.25<=h<=.35 for h in x[:10]) for x in z),good=np.mean([sum(.25<=h<=.35 for h in x) for x in z]),r=np.mean([x['ret'] for x in rows]),load=np.median([x['load_rms'][0] for x in rows]),v=np.median(outs[:,3]) if len(outs) else 0.,horizontal=np.median(np.linalg.norm(outs[:,1:3],axis=1)) if len(outs) else 0.)
def score(s):
    return s['r']+s['hits']*.6+s['good']+6*s['ten']/s['n']
def mini(s):return [round(float(s[k]),3) for k in ('hits','ten','good','r','load','v','horizontal')]
def fit(S,reg):
    y=np.array([x[0] for x in S]);D=np.array([x[1] for x in S])
    print('n',len(S),'resid',np.round(np.median(y,axis=0),2),'Jac bias',np.round(np.median(D[:,:,:,0],axis=0),1).tolist(),flush=True)
    # Robust weighting, same prior for every output joint. Damping of the
    # fit is a trust region for this update, never a bound on commanded angles.
    weights=(1+np.sum(y*y,axis=1)/16)**(-.25)
    A=(D*weights[:,None,None,None]).reshape(-1,48)
    b=(y*weights[:,None]).reshape(-1)
    penalty=np.tile([1.,.36,.36,.7,.7,.7,.7,.8],6)*reg
    delta=np.linalg.solve(A.T@A/len(S)+np.diag(penalty**2),-A.T@b/len(S))
    return delta.reshape(6,8)
def main():
    name=sys.argv[1]
    with np.load(name+'.npz') as z:p=dict(z)
    tag=sys.argv[2];start=int(sys.argv[3])
    with Pool(11) as pool:
        for i in range(int(sys.argv[4])):
            s0=start+i*200
            S=[x for x in pool.imap(perturb,[(s0+k,p,i) for k in range(33)]) if x is not None]
            d=fit(S,13.+i*2)
            models=[adjust(p,step*d) for step in (0.,.55,1.,1.45)]
            test=list(zip(*pool.imap(trial,[(k,models) for k in range(s0+60,s0+93)])))
            vals=list(map(summary,test))
            print('iter',i,[mini(v) for v in vals],flush=True)
            j=int(np.argmax(list(map(score,vals))))
            with open(tag+'.jsonl','a') as f:print(json.dumps(dict(generation=i,start=s0,scores=vals,chosen=j,d=d.tolist())),file=f)
            p=models[j];np.savez(tag+str(i)+'.npz',**p)
            np.savez(tag+'_best.npz',**p)
if __name__=='__main__':main()

