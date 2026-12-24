from kinematics import *
from search import ranking
def mount(mode):
    # normal of top rubber in tool coordinates, longitudinal axis of handle, handle midpoint
    if mode==0: return np.array([0.,-1.,0.]),up,np.array([.001741886,0.,.225])
    if mode==1: return np.array([0.,1.,0.]),up,np.array([.001741886,0.,.225])
    # transverse handle between jaws
    return np.array([0.,0.,1 if mode in [2,3] else -1.]),np.array([0.,1. if mode%2==0 else -1.,0.]),np.array([.001741886,0.,.225])
def objframe(mode):
    n,d,m=mount(mode)
    return np.stack([np.cross(d,n),d,n],1),m
def config(mode,az):
    n,d,m=mount(mode)
    rot=orient(az)
    f=np.stack([rot[:,:,0],rot[:,:,2],-rot[:,:,1]],2)
    return f@objframe(mode)[0].T,m+.135*d+.006*n
def project(P,cam):
    c=cams[cam];m=np.array(c['T'])
    p=(P-m[:3,3])@m[:3,:3]
    xy=(p@np.array(c['K']).T)[:,:2]/p[:,2:3]
    return xy,p[:,2]
def validcam(pos):
    ok=np.ones(len(pos),bool)
    for name in ['left','right']:
        uv,z=project(pos,name)
        ok&=(z>.2)&(uv>30).all(1)&(uv<np.array(cams[name]['size'])-30).all(1)
    return ok
def sweep(m):
    sites=np.array(list(itertools.product(np.arange(-.24,.241,.06),[-.71,-.77,-.83,-.89,-.95],[.30,.34,.38],np.arange(-110,111,10))),float)
    sites=sites[validcam(sites[:,:3]+[0,0,.165])]
    rots,off=config(m,sites[:,3])
    L=[]
    seeds=[[78,-75,100,-45,-65,-178],[105,-65,100,-200,65,-5],[75,-65,100,-210,-100,0],[105,-65,100,-35,95,170]] if m<2 else [[80,-75,95,-100,-90,0],[100,-75,95,-210,90,0],[75,-55,100,55,-85,0],[105,-50,95,-125,90,0]]
    for seed in seeds:
        q,J,ok=ik(sites[:,:3],rots,np.radians(seed),off,steps=17)
        q=(q+np.pi)%(2*np.pi)-np.pi
        q[:,3]=np.where(q[:,3]>1.9,q[:,3]-2*np.pi,q[:,3])
        good=ok&(gap(q)>50)&(q[:,2]>np.radians(50))&(q[:,2]<np.radians(124))&(q[:,1]<0)&(np.abs(np.sin(q[:,4]))>.50)&(abs(q[:,3])<3.8)
        L.append(np.c_[sites[good],q[good]])
    u=np.vstack(L)
    u=u[np.unique(u.round(4),axis=0,return_index=True)[1]]
    if not len(u):return
    offsets=np.array(list(itertools.product([-1,1],repeat=3)))*.2
    offsets=np.vstack([offsets,np.eye(3)*.2,-np.eye(3)*.2,[0]*3])
    rot=config(m,u[:,3])[0]
    q,J,ok=ik((u[:,None,:3]+offsets).reshape(-1,3),rot.repeat(len(offsets),0),u[:,4:].repeat(len(offsets),0),off)
    stats=score(q,J)
    good=ok&(stats[:,4]>38)&(stats[:,5]>.085)&(abs(q-u[:,4:].repeat(len(offsets),0)).max(1)<1.50)
    ok=good.reshape(-1,len(offsets))
    stats=stats.reshape(len(u),len(offsets),-1)
    worst=stats.min(1);central=stats[:,-1]
    result=np.c_[u,ok.sum(1),worst,central]
    print('mode',m,'center',len(u),'corners',np.sum(result[:,10]==15),flush=True)
    valid=np.flatnonzero(result[:,10]==15)
    if len(valid)==0:return
    q0=u[valid,4:];p=u[valid,:3];r0=rot[valid]
    tilts=np.array([[a,b,0] for a,b in [(1,0),(-1,0),(0,1),(0,-1)]])
    R=Rot.from_rotvec(np.radians(tilts*10)).as_matrix()
    q1,J,ok=ik(p.repeat(4,0),(R[None]@r0[:,None]).reshape(-1,3,3),q0.repeat(4,0),off)
    ok&=(gap(q1)>38)&(score(q1,J)[:,5]>.085)
    keep=ok.reshape(len(valid),4).all(1)
    z=result[valid][keep]; w=ranking(z)
    sides=np.array(q.reshape(len(u),len(offsets),6)[valid][keep])
    angles=q1.reshape(-1,4,6)[keep]
    return np.c_[z,w,np.full(len(w),m)],np.concatenate([sides,angles],axis=1)
def make():
    data=[s for m in range(6) if (s:=sweep(m)) is not None]
    table=np.vstack([s[0] for s in data]);qs=np.concatenate([s[1] for s in data])
    np.savez('shortlist.npz',table=table,qs=qs)
    print('passed',len(table))
if __name__=='__main__':make()
