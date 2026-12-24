from zone import *
def sidepoints(P,name,q):
    a=cams[name];T=frames(q).get(a['parent'],np.eye(4))@np.array(a['T_parent_optical'])
    c=a.get('profiles',{}).get('640x480',a)
    f=np.array(c['K']);v=(P-T[:3,3])@T[:3,:3]
    x,y=(v[:,:2]/v[:,2:3]).T;k1,k2,p1,p2,k3=c['D']
    rr=x*x+y*y;m=1+k1*rr+k2*rr**2+k3*rr**3
    z=np.c_[x*m+2*p1*x*y+p2*(rr+2*x*x),y*m+p1*(rr+2*y*y)+2*p2*x*y,np.ones(len(v))]
    return (z@f.T)[:,:2],v[:,2],f
def margins(p,q):
    a=np.arange(72)*np.pi/36
    targets=np.vstack([np.stack([.073*np.sin(a),.073*np.cos(a),a*0+h],1) for h in [.02,.115,.14]])+p
    for n in ['left','right','shoulder_down']:
        u,d,f=sidepoints(targets,n,q)
        center,d0,_=sidepoints(p+np.array([[0,0,.02],[0,0,.11]]),n,q)
        print(n,center.round(1).ravel(),'d',(.04*f[0,0]/d0).round(1),'margins',np.min(np.minimum(u[:,1],(1080 if n.startswith('sh') else 480)-u[:,1])-f[0,0]*.024/d,axis=0).round(1),np.min(np.minimum(u[:,1],(1080 if n.startswith('sh') else 480)-u[:,1])[:144]-f[0,0]*.024/d[:144],axis=0).round(1))
if __name__=='__main__':
    base,q,r,o=selected();Q=[];table=[]
    ds,rs=probes()
    for y in [-1.03,-1.08,-1.13]:
        for z in [.34,.36,.38,.40,.42]:
            p=np.array([0.,y,z]);u,j,k=ik(p,r,q,o);v,st,k=points(p+ds,rs@r,u[0],o)
            print(y,z,k.sum(),score(u,j)[0,:3].round(3),np.linalg.inv(j[0])[3,2].round(3),st.min(0)[:3].round(3))
            if y==-1.03:margins(p,u[0])
            Q.append(v);table.append(np.r_[p,u[0]])
    np.savez('low.npz',q=Q,table=table)
