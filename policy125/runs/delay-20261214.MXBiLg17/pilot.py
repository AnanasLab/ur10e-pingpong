from bench import *
from timed import Anticipate
def worker(args):
    mat,idx,conf=args;select('high')
    rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    with Task(False,width=.0285,d=mat) as task:
        wrap(task);part=Anticipate(**conf)
        output=[]
        for i in idx:
            d=trial(task,rows[i],part,20,'proxy',delay=9);ev=d['events'];h=d['h']
            ok=len(ev)==20 and h[-5:].min()>=.25 and h[-5:].max()<=.35
            output.append((mat,i,int(ok),len(ev),float(np.median(h[-5:])),float(d['offset'].max())))
            if i==0:
                np.savez_compressed('first%d.npz'%mat,**d)
        return output
if __name__=='__main__':
    with Pool(5) as pool:
        for r in pool.imap(worker,[(d,range(i,i+2),{}) for i in range(0,10,2) for d in (25,45)]):
            print(np.round(r,3),flush=True)
