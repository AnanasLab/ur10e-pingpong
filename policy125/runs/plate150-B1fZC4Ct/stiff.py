import os
os.environ.update(BLADE='plate',SUB='24')
from plant import *
from plate import FACE
def measure(damping,x,y,h):
 p=Plant();q=p.q.copy()
 p.m.pair_solref[-1,1]=-damping;p.m.pair_solref[-1,0]=-4000000;p.m.pair_solimp[-1,:2]=.985
 p.ball.qpos[:3]=FACE+[x,y,h+.02]
 p.log_vertical=True
 for j in range(77):
    p.step(q)
    if len(p.impacts) and p.d.time>p.impacts[-1]+.015:break
 v=np.array(p.vertical)
 return max(v)/(-min(v)) if p.impacts else np.nan
if __name__=='__main__':
 rows=[]
 for k in [.001,60,100,150,210,280,350]:
    obs=[measure(k,0,0,h) for h in [.25,.39,.5]]
    print(k,np.round(obs,4),flush=True)
    rows.append([k,np.median(obs)])
 np.savetxt('stiff.csv',rows,delimiter=',')
