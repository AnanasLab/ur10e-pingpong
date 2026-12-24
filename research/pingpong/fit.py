from learn import *
from multiprocessing import Pool
hard=conf.copy()
hard[:14]=[.88,.95,.110,.026,30,.002,.025,.085,.014,.025,.06,.006,.05,.007]
def evaluate(args):
    p,seed,goal=args
    y=run(p,hard,seed,42,goal)
    return ((.78*np.minimum(1,y[:,0]/goal)+.22*(y[:,0]>=goal)-.08*(y[:,3]/.04)-.04*(y[:,6]/.34)-.025*(y[:,7]/.1)).mean())
if __name__=='__main__':
    rng=np.random.default_rng(20261214)
    lo=[.258,1.36,-.16,.22,.11,7,.55,.070,.108]
    hi=[.266,1.576,.68,1.10,.47,22,1.25,.21,.23]
    mu=np.r_[json.load(open("harmonic.json")),.12];mu[0]=.266
    scale=np.array([.004,.065,.18,.21,.11,4,.22,.04,.05])
    sd=scale.copy();hist=[]
    with Pool(6) as pool:
        for i in range(19):
            X=np.clip(rng.normal(mu,sd,(48,len(mu))),lo,hi)
            X[0]=mu
            val=np.array(pool.map(evaluate,[(x,1000+i*100,[25,55,100][min(i//6,2)]) for x in X]))
            elite=X[(-val).argsort()[:9]]
            mu=.25*mu+.75*elite.mean(0)
            sd=np.maximum(.38*sd+.62*elite.std(0),scale*.055)
            hist.append([i,mu.tolist(),float(val.max()),elite[0].tolist()])
            print(i,mu.round(4),round(val[0],3),round(val.max(),3),flush=True)
            json.dump(hist,open('fit.json','w'),indent=2)
        candidates=np.array([a for row in hist[::2] for a in (row[1],row[3])])
        scores=np.mean([pool.map(evaluate,[(x,70000+100*j,100) for x in candidates]) for j in range(6)],axis=0)
        p=candidates[scores.argmax()]
        print('validation',scores,'final',p)
        json.dump(p.tolist(),open('policy.json','w'),indent=2)
