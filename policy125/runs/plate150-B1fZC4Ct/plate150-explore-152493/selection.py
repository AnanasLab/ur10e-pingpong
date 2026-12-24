"""Model-selection leg. Learn a speed-dependent strike with phase x incoming features.
No per-joint priors. Scalar proposals perturb the direction found by the policy search."""
import cached
from mix import *
original=cached.forward
def extended(x,z):
    y=original(x,z)
    if 'cross' in z:y[:6]+=z['cross']@(x[306:308]*x[312])
    return y
cached.forward=extended
def total(rows):
    a=summary(rows)
    extra=np.mean([sum(.25<=l<=.35 and .25<=h<=.35 for l,h in zip(x['heights'],x['heights'][1:])) for x in rows])
    return score(a)+extra+6*a['band']/a['n']
def run(job):
    k,ids=job
    return [(i,rollout((k,models[i],0.,365,False))[-1]) for i in ids]
def select(pool,ids,start,num,count):
    met={i:[] for i in ids}
    groups=[ids[i:i+7] for i in range(0,len(ids),7)]
    jobs=[(seed,group) for seed in range(start,start+num) for group in groups]
    for batch in pool.imap(run,jobs):
        for i,row in batch:met[i].append(row)
    rank=sorted(ids,key=lambda i:total(met[i]),reverse=True)
    for i in rank:
        s=summary(met[i])
        with open('select.jsonl','a') as f:print(json.dumps(dict(id=i,params=args[i],start=start,n=num,score=total(met[i]),summary=s)),file=f)
    for i in rank[:3]:
        print('stage',num,i,np.round(args[i],4).tolist(),mini(summary(met[i])),'band',summary(met[i])['band'],flush=True)
    np.savez('chosen%d.npz'%num,**models[rank[0]])
    return rank[:count]
def candidate(q,s,angle,g,h):
    p=dict(q)
    p[W]=q[W].copy()
    D=q[W][:,146:148]
    T=np.stack([-D[:,1],D[:,0]],1)
    p[W][:,146:148]=D*s+T*angle
    p['cross']=(D*g+T*h).astype(np.float32)
    return p
if __name__=='__main__':
    rng=np.random.default_rng(7441)
    source=loadfile('startfit')
    options=[loadfile('blend'),mix(source,loadfile('fit4'),.05),mix(source,loadfile('fit4'),.18),mix(source,loadfile('fit2'),.065)]
    args=[];models=[]
    for i,q in enumerate(options):
        for j in range(17):
            vals=[1.,0.,0.,0.] if not j else rng.normal([1,0.,-.45,0],[.17,.155,.39,.2]).tolist()
            args.append([i]+vals);models.append(candidate(q,*vals))
    with Pool(12) as pool:
        a=select(pool,list(range(len(models))),8300000,6,12)
        a=select(pool,list(dict.fromkeys([0,17,34,51]+a)),8300500,16,4)
        a=select(pool,list(dict.fromkeys([0,17,34]+a)),8301000,44,1)

