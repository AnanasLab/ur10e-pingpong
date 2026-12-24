from flights import *
from policy import Participant
from types import SimpleNamespace
from dataclasses import replace
from forecast import unit
import csv,sys
def proxy(task,seed):
    e=task.e;rng=np.random.default_rng(seed)
    e.scene.cfg=replace(e.scene.cfg,cameras=('wrist',))
    bias=rng.normal(0,.15)
    def capture(links,states):
        T=cameras(links)['wrist']
        d=(states['ball']['pose'][:3,3]-T[:3,3])@T[:3,:3]
        r=np.linalg.norm(d)
        u=unit(unit(d)+np.r_[rng.normal(0,.38,2)/217,0.])
        return dict(wrist=np.r_[u,.02/(.02/r+(rng.normal(0,.31)+bias)/434)])
    e.scene.capture=capture
def run(task,row,part,source='proxy',number=10):
    from policy import detect,directions,position
    task.touch.clear();part.reset()
    if source=='proxy':proxy(task,int(row[0])*64+int(row[1]))
    e=task.e;c=e.controller
    o=task.reset(row[4:7],row[7:13])
    series=[];bounces=[];peak=-1.;cost=[];reason='timeout'
    for j in range(40*number+16):
        f,R=task.face();x,v=read(e,'ball')
        gap=(x-f)@R[:,2]-.020
        peak=max(peak,gap)
        series.append(np.r_[DT*j,x-P,v[:3],f-P,R[:,2],o['q'],o['dq'],tool(c)-f,float(c.blocked),float(e.scene.pinched),part.tilt])
        if len(task.touch)>len(bounces):
            if bounces and peak<.03:reason='low';break
            bounces.append([*task.touch[-1],peak]);peak=0.
            if len(bounces)==number:reason='goal';break
        if x[2]<P[2]-.05:reason='miss';break
        start=time.perf_counter()
        if source=='proxy' and o['image'] is not None:
            t=o['time']-o['image_age']
            if t>part.stamp+.0001:
                part.stamp=t;part.take(o['time'],t,*position(*directions(o['q_image']),o['image'],0.))
            o=dict(o,image=None)
        q,w=part.policy(o)
        cost.append((time.perf_counter()-start)*1000)
        o=e.step(q,w)
    a=np.array(series)
    log=[int(row[0]),int(row[1]),part.method,part.kp,part.kv,len(bounces),reason,j*DT,part.valid,part.exposures,len(part.pred),a[:,28].sum(),a[1:,29].mean(),np.max(np.linalg.norm(a[:,25:28],axis=1)),np.percentile(cost,95)]
    return log,a,np.array(bounces),np.array(part.pred)
header='seed,id,method,kp,kv,hits,reason,seconds,detected,exposures,predictions,blocked,pinched,max_drift,p95_policy_ms'
def worker(job):
    cfg,idx,number=job
    part=Participant(**cfg)
    trials=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    with Task(False,width=.0285) as task:
        wrap(task)
        return [run(task,trials[i],part,number=number)[0] for i in idx]
if __name__=='__main__':
    jobs=[(dict(method=m,kp=p,kv=v),range(j,j+8),10) for m,p,v in [('level',0,0),('pd',.75,.32),('mlp',.94,.3),('mlp',.52,.33),('mlp',.35,.19),('mlp',.8,.14)] for j in (0,8)]
    with Pool(5) as pool,open('pilot.csv','w') as file:
        file.write(header+'\n')
        for results in pool.imap(worker,jobs):
            csv.writer(file).writerows(results)
            print(results[0][2:5],[x[5] for x in results],[x[6] for x in results],flush=True)
