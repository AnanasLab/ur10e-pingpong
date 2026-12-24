from cases import *
def estimate(r,z,vertical=0,ww=1,gate=True,drag=0,lag=0):
 t=r[:,1]-z[3];w=r[:,2]==0;o=r[:,3:6];u=r[:,6:]
 t=t+lag*(r[:,2]==2)
 g=-9.81
 h=.02+t*(z[8]-9.81*(z[3]-z[2]))+.5*g*t*t
 h+=drag*(z[8]-9.81*(z[3]-z[2]))**2*t*t*.5
 h+=.0
 h0=np.linalg.norm(u[:,:2],axis=1)
 m=np.array([u[:,1],-u[:,0]]).T/h0[:,None]
 n=u[:,:2]*u[:,2,None]/h0[:,None]
 A=np.c_[m,m*t[:,None]]
 b=(m*o[:,:2]).sum(1)
 keep=~w|(~np.array(gate) if False else (abs(o[:,2]+(z[5]+z[7]*t-o[:,1])*u[:,2]/np.minimum(-.1,u[:,1])-h)<.055)) if gate else np.ones(len(r),bool)
 wt=np.where(w,ww,1.)*keep
 if vertical:
  A=np.vstack([A,np.c_[n,n*t[:,None]]]);b=np.r_[b,(n*o[:,:2]).sum(1)+(h-o[:,2])*h0];wt=np.r_[wt,vertical*wt*(~w)]
 weights=wt
 for _ in range(4):
  V=A.T*weights
  x=np.linalg.solve(V@A+np.diag([1e-8,1e-8,.0001,.0001]),V@b)
  weights=wt/np.sqrt(1+((A@x-b)/.004)**2)
 return x
if __name__=='__main__':
 C=list(cases())
 print('base',stats([z[4]-h[1] for _,h,z,r in C]))
 for v,w,g in [(0,1,False),(0,0,True),(0,1,True),(0,5,True),(.25,2,True),(1,3,True)]:
  e=np.array([estimate(r,z,v,w,g)[:2]-h[1:3] for _,h,z,r in C])
  print(v,w,g,stats(e[:,0]),stats(e[:,1])[:4],np.round(e[-42]*1000,1))
