from series import Task,wrap,proxy,read,DT,P,tool,np,Path,Pool,csv,sys,time
from pose_select import select
from higher import Loft
from policy import Participant
from dataclasses import replace
def trial(task,row,part,n=18,source='proxy',delay=0,disturb=1.,cutoff=True):
    e=task.e;task.touch.clear();part.reset();samples=[]
    if source=='proxy':
        proxy(task,int(row[0])*64+int(row[1]))
        capture=e.scene.capture
        def limited(links,objects):
            a=capture(links,objects)['wrist']
            if cutoff and (abs(a[1])+.02/a[3]>.542*a[2] or abs(a[0])>.89*a[2]):a[:]=np.nan
            return dict(wrist=a)
        e.scene.capture=limited;part.cal=0.
    v=row[7:13].copy();v[:2]*=disturb
    o=task.reset(row[4:7],v);c=e.controller
    from collections import deque
    lag=deque([(o['q'],.0285)]*delay)
    stop='time';touches=0;peak=0
    for j in range(90*n+16):
        f,R=task.face();x,v=read(e,'ball')
        peak=max(peak,(x-f)@R[:,2]-.020)
        samples.append(np.r_[j*DT,x-P,v,f-P,R[:,2],o['q'],o['dq'],tool(c)-f,c.blocked,e.scene.pinched,part.tilt])
        if len(task.touch)>touches:
            if touches and peak<.03:stop='low';break
            touches+=1;peak=0.
            if touches>=n:stop='goal';break
        if x[2]<P[2]-.065:stop='miss';break
        lag.append(part.policy(o))
        o=e.step(*lag.popleft())
    a=np.array(samples);ev=np.array(task.touch[:touches])
    h=[];speed=[];z=[];offset=[]
    for i,b in enumerate(ev):
        k=max(1,round(b[0]/DT))
        speed.append((a[k,9]-a[k-1,9])/DT)
        z.append(a[k,9]);offset.append(np.linalg.norm(a[k,7:9]-b[1:3]))
        if i+1<len(ev):
            span=a[(a[:,0]>=b[0])&(a[:,0]<ev[i+1,0])]
            h.append(span[:,3].max()-.02-a[k,9])
    return dict(a=a,events=ev,h=np.array(h),speed=np.array(speed),z=np.array(z),offset=np.array(offset),logs=np.array(part.logs),pred=np.array(part.pred),obs=np.array([[t,*x] for t,x in part.history]),accepted=part.found,seen=part.total,stop=stop)
def demo():
    rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1);select('high')
    with Task(False,width=.0285) as t:
        wrap(t)
        for j in [0,1,2,3]:
            r=trial(t,rows[j],Loft());a=r['a']
            print(j,r['stop'],'h cm',np.round(r['h']*100,1),'\nv cm/s',np.round(r['speed']*100,1),'z mm',np.round(r['z']*1000,1),'maxxy',np.round(r['offset']*1000,1),'obs',r['accepted'],r['seen'],'blocks',a[:,28].sum(),flush=True)
            if j==0:np.savez_compressed('demo.npz',**r)
if __name__=='__main__':demo()
