"""Evaluate absolute alignment from RGB before presenting the ball. No robot interface."""
from winter150 import *
from scipy.optimize import least_squares
def tool(q):return ctrl.poses(ctrl.target(q,WIDTH))['tool0']
def predict(x,R):
    T=tool(Q)
    p=T[:3,:3].T@(x-T[:3,3])
    n=T[:3,:3].T@R[:,2]
    def objective(q):
        f=tool(q);center=f[:3,3]+f[:3,:3]@p;normal=f[:3,:3]@n
        return np.r_[center-FACE,.4*(normal-[0,0,1]),.04*(q-Q)]
    return least_squares(objective,Q,bounds=(ctrl.MIN[:6],ctrl.MAX[:6])).x
def angle(R):return np.rad2deg(np.arccos(np.clip(R[2,2],-1.,1.)))
def score(row):
    x=np.array(row['xyz']);R=np.array(row['Rot'])
    target=predict(x,R)
    b=Bench(episode(row['seed']),contact_hz=24000)
    try:
        held=b.grip()
        b.goal=target
        prior=angle(b.R);blocked=False
        for t in range(160):
            v=b.advance();blocked|=bool(b.control.blocked)
        return dict(seed=row['seed'],prior=prior,after=angle(b.R),err_mm=np.linalg.norm(v['x']-FACE)*1000,held=held and b.supported(),blocked=blocked,q6=float(np.degrees(target[5])),sat=b.sat)
    finally:b.close()
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(5) as pool:
        a=pool.map(score,[row for row in json.load(open('alignment.json')) if 'Rot' in row])
    Path('level.json').write_text(json.dumps(a,indent=2,default=float))
    for k in ['prior','after','err_mm','q6']:print(k,np.percentile([r[k] for r in a],[0,50,90,100]))
    print(len(a),'held,blocked,sat,lower bound',*[sum(r[k] for r in a) for k in ['held','blocked','sat']],sum(r['q6']<.01 for r in a))

