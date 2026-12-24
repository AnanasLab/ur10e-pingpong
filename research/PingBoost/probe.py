from bench import *
from wristlift import Loft as Lift
def probe(config):
    d,idx=config
    select('high');rows=np.loadtxt("trials.csv",delimiter=',',skiprows=1)
    with Task(False,width=.0285,d=d) as task:
        wrap(task)
        r=trial(task,rows[idx],Lift(),20,'proxy')
        return d,idx,len(r['h'])+1,np.round(100*r['h'],1),round(r['offset'].max()*1e3),r['a'][:,28].sum()
if __name__=='__main__':
    with Pool(5) as pool:
        for result in pool.imap(probe,[(d,i) for i in range(8) for d in [45,25]]):print(*result,flush=True)
