from pose import *
def selected(az=0,x=0.,y=-.83,z=.34):
    tab=np.load(root/'shortlist.npz')['table']
    t=tab[(tab[:,-1]==4)&(np.max(abs(tab[:,:4]-[x,y,z,az]),1)<.0001)]
    a=t[np.argmax(t[:,-2])];return a[:3],a[4:10],*config(4,az)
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
if __name__=='__main__':
    pp,rr=probes()
    cases=[]
    for az in [0,10,20,30,-10,-20]:
        for x,y,z in [(0,-.83,.34),(.06,-.83,.34),(0,-.77,.34),(0,-.89,.34),(0,-.83,.3)]:
            try:pos,q,R,off=selected(az,x,y,z)
            except ValueError:continue
            w,S,k=points(pos+pp,rr@R,q,off)
            cases.append((np.r_[x,y,z,az,q],w,k,S))
    names,qs,K,s=map(np.array,zip(*cases))
    np.savez('probe.npz',names=names,q=qs,k=K,s=s)
    print(len(names),'scenarios kinematics',K.sum(1))
