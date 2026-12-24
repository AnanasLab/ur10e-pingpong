from placement import *
from task import Task,R0
from exact import trial,wrap,make_controller
from design import release
from timed import Anticipate
from sorbonne.proximity import StandProbe

def test(p):
    P[:]=p;Q[:]=ik(P)
    with Task(False,width=.0285) as task:
        wrap(task)
        e=task.e
        for i in [0,1,2]:
            d=trial(task,release(i),Anticipate(ticks=9),n=12,source='proxy',delay=9)
            a=d['a']
            print('p',p,i,d['stop'],len(d['events']),np.round(d['h']*100,1),'blocked',sum(a[:,28]),'max z range',np.ptp(a[:,9]))
        o=task.reset([.4,.25,.04]);q=Q.copy();q[5]+=np.pi
        closest=3.;probe=StandProbe()
        for j in range(650):
            o=e.step(q,.0285)
            if j%10==0:
                near=probe.query(e.controller.frames,.15)
                closest=min([closest]+[v['separation'] for v in near if v['part'].startswith(('guard','Clear','Printed'))])
            if e.controller.blocked or (np.max(abs(o['q']-q))<1.e-6 and np.max(abs(o['dq']))<1.e-5):break
        print('flip',p,j,(j+1)*.008, np.round(task.face()[1][:,2],3),o['q'][-1],e.controller.why,closest,flush=True)
if __name__=='__main__':
    for p in [[.1,-1.03,.14],[0.,-1.12,.14],[.1,-1.03,.16],[.0,-.95,.16]]:test(p)
