from pose import *
def high():
    a=np.load(root/'search.npz')['sites'][976]
    assert np.allclose(a[:4],[.1,-1.03,.58,0.])
    return a[:3],a[4:10],*config(0,0)
def points(P,R,q,off):
    w,J,k=ik(P,R,q,off,steps=11)
    S=score(w,J)
    k&=(S[:,4]>=33)&(S[:,5]>.045)&(np.max(abs(w-q),1)<1.9)
    return w,S,k
def probes():
    p=np.array(list(itertools.product([-.2,0,.2],repeat=3)))
    dr=np.deg2rad(np.arange(8)*45)
    tilt=Rot.from_rotvec(np.radians(10)*np.c_[np.sin(dr),np.cos(dr),dr*0]).as_matrix()
    r=np.concatenate([np.eye(3)[None],tilt])
    return np.repeat(p,len(r),axis=0),np.tile(r,(len(p),1,1))
def reach(q0,off):
    pos,rot,J=fk(q0,off)
    a=np.concatenate([-np.eye(3),np.eye(3)])
    axes=np.vstack([np.c_[a,a*0],np.c_[a*0,a]])
    w=np.tile(q0,(12,1));Q=[];K=[];P=[]
    for i in range(1,111):
        d=i*.005*axes[:,:3]
        o=Rot.from_rotvec(np.radians(i)*axes[:,3:]).as_matrix()@rot
        v,JJ,ok=ik(pos+d,o,w,off,steps=4)
        st=score(v,JJ)
        ok&=(st[:,4]>=33)&(st[:,5]>.045)&(np.max(abs(w-v),1)<.15)
        w[ok]=v[ok];Q.append(w.copy());K.append(ok);P.append(st)
    return np.array(Q).swapaxes(0,1),np.array(K).T,np.array(P).swapaxes(0,1)

def selected():
    _,q,r,off=high()
    p=np.array([0.,-1.12,.405])
    w,J,k=ik(p,r,q,off)
    assert k.all()
    return p,w[0],r,off
