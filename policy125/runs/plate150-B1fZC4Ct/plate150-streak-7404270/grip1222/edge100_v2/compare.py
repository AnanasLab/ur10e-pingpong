import sys
exec(open(sys.argv[1]+'/fit_xy.py').read().split('x=least_squares')[0])
rng=np.random.default_rng(42)
for mode in ['old','new']:
 err=[]
 for _ in range(120):
  p=[0,0,.03193 if rng.random()<.25 else rng.uniform(.032,.4),1] if mode=='old' else [-1.397074,-.426387,rng.uniform(.30,.40),rng.uniform(.22,.70)]
  err.extend(calc(p)[test]*1000)
 print(mode,np.percentile(np.linalg.norm(err,axis=1),[50,90]),np.median(err,axis=0))
