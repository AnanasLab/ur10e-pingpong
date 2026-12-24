from pose import *
def scan():
    sites=np.array(list(itertools.product(np.arange(-.30,.31,.10),[-.63,-.73,-.83,-.93,-1.03],[.28,.34,.42,.50,.58],np.arange(-160,161,20))),float)
    rot,off=config(0,sites[:,3])
    seeds=[[75,-75,110,-35,90,180],[75,-90,100,-10,-90,180],[75,-70,95,-205,95,0],[75,-85,90,-195,-80,0],[75,5,-100,95,85,180],[75,-5,-100,105,-90,180],[75,5,-105,-80,85,0],[75,5,-105,-80,-90,0]]
    L=[]
    for seed in seeds:
        q,j,ok=ik(sites[:,:3],rot,np.radians(seed),off,steps=16)
        q=(q+np.pi)%(2*np.pi)-np.pi
        q[:,3]=np.where(q[:,3]>1.7,q[:,3]-2*np.pi,q[:,3])
        good=ok&(gap(q)>44)&(abs(q[:,2])>np.radians(40))&(abs(q[:,2])<np.radians(138))&(abs(np.sin(q[:,4]))>.45)&(abs(q[:,0])<2.95)
        L.append(np.c_[sites[good],q[good]])
    u=np.vstack(L);u=u[np.unique(u.round(4),axis=0,return_index=True)[1]]
    print('center',len(u),flush=True)
    offsets=np.array(list(itertools.product([-1,1],repeat=3)))*.2
    offsets=np.vstack([offsets,np.eye(3)*.2,-np.eye(3)*.2,[0]*3])
    allq=[];allst=[];allok=[]
    for v in np.array_split(u,max(1,len(u)//420)):
        rot=config(0,v[:,3])[0]
        q,J,ok=ik((v[:,None,:3]+offsets).reshape(-1,3),rot.repeat(len(offsets),0),v[:,4:].repeat(len(offsets),0),off,steps=8)
        st=score(q,J)
        ok&=(st[:,4]>33)&(st[:,5]>.055)&(abs(q-v[:,4:].repeat(len(offsets),0)).max(1)<1.55)
        allq.append(q.reshape(-1,15,6));allok.append(ok.reshape(-1,15));allst.append(st.reshape(-1,15,6))
    w=np.vstack(allq);S=np.vstack(allst);k=np.vstack(allok);ok=k[:,8:].all(1)&(k.sum(1)>=12)
    print('axes',ok.sum(),'cube',k.all(1).sum(),flush=True)
    np.savez('search.npz',q=w[ok],sites=u[ok],s=S[ok],k=k[ok])
if __name__=='__main__':scan()
