from evaluate import *
from zone import *
from multiprocessing import Pool
p,q,r,off=selected()
optics('aim')
side('left',.5)
def reconstruct(t):
    norm=np.c_[t[:,5:7],np.ones(len(t))]
    ang=np.arctan(np.linalg.norm(t[:,5:7],axis=1))
    R=Rot.from_rotvec(np.cross(up,norm)/np.maximum(1e-14,np.linalg.norm(t[:,5:7],axis=1))[:,None]*ang[:,None]).as_matrix()@r
    P=p+t[:,4,None]*up
    w,J,k=ik(P,R,q,off,steps=4)
    assert k.all()
    # Full precision final step to avoid amplifying IK tolerances in q''.
    v,o,J=fk(w,off)
    e=np.c_[P-v,Rot.from_matrix(R@o.transpose(0,2,1)).as_rotvec()]
    w+=np.linalg.solve(J,e[:,:,None])[:,:,0]
    assert np.max(abs(fk(w,off)[0]-P))<1e-9
    return w
def check(i):
    y,t=run(policy,hard,SEED+i,1,100,True)
    w=reconstruct(t);dt=t[1,0]
    xyz,rot,J=fk(w,tcp)
    vel=np.diff(w,axis=0)/dt
    return [int(i),int(y[0,0]),abs(vel).max(),abs(np.diff(vel,axis=0)/dt).max(),np.linalg.norm(np.diff(xyz,axis=0),axis=1).max()/dt,np.linalg.norm(Rot.from_matrix(rot[1:]@rot[:-1].transpose(0,2,1)).as_rotvec(),axis=1).max()/dt]
def save():
    y=np.load('test_pair.npz')['y']
    index=np.argmax(np.where(y[:,0]==100,y[:,2],-1))
    fail=np.argmin(abs(y[:,0]-11))
    for title,i,pol in [('demo',index,policy),('flat',index,list(cases())[1][1]),('loss',fail,policy)]:
        res,t=run(pol,hard,SEED+int(i),1,100,True)
        w=reconstruct(t)
        print(title,i,res,flush=True)
        np.savez_compressed(title+'.npz',q=w,t=t,trial=i,stats=res)
    print('stroke',t[:,4].min(),t[:,4].max())
if __name__=='__main__':
    save()
    with Pool(5) as pool:
        a=np.array(pool.map(check,range(1024),chunksize=6))
        np.savetxt('audit.csv',a,delimiter=',',header='index,hits,joint_speed,joint_acc,tcp_speed,angular_speed',comments='')
        print(a.max(0),(a[:,3]>3).sum(),(a[:,4]>.1).sum(),(a[:,5]>.175).sum())
