import sys,numpy as np,json
import roll150 as w
from multiprocessing import Pool
from player150 import Player
import arc150
def run(job):
    seed,mode=job
    if mode=='arc':
        w.Player=arc150.Player;w.forward=arc150.forward
        with np.load('post.npz') as z:p=[z[n] for n in z.files]
    else:
        w.Player=Player;w.forward=lambda x,z:np.zeros(7)
        Player.lead,Player.gain,Player.follow,Player.pitch=map(float,mode.split(','))
        p={}
    r=w.rollout((seed,p,0.,365,True))[-1]
    return dict(mode=mode,**r)
if __name__=='__main__':
    dest,n,seed,*modes=sys.argv[1:]
    with Pool(7) as pool,open(dest+'.jsonl','w') as f:
        for r in pool.imap(run,[(int(seed)+i,m) for m in modes for i in range(int(n))]):
            print(json.dumps(r),file=f,flush=True)

