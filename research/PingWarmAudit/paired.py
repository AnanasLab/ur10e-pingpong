"""Hold episode constants fixed, re-draw only dynamic sensor and command noise."""
from variants import *
def both(e,ids):
    diff(e,ids)
    vzero(e,ids)
if __name__=='__main__':
    for name,fn in [('diff',diff),('vzero',vzero),('both',both)]:
        a,_=run('rep_'+name,np.repeat(failed,100),4605103,fn)
        print(name,(a.reshape(-1,100)==10).sum(1),flush=True)
    for name,fn in [('nom',None),('diff',diff),('vzero',vzero),('both',both)]:
        a,_=run('all_'+name,np.repeat(np.arange(400),5),7287047,fn)
        print('all',name,int((a<10).sum()),'of',len(a),flush=True)
