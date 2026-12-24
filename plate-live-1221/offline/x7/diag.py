from cases import *
b=[]
for tag,h,z,r in cases():
 if abs(z[3]-h[0])>.035:continue
 w=r[:,2]==0
 v=z[8]-9.81*(z[3]-z[2]);t=r[:,1]-z[3];height=.02+v*t-4.905*t*t
 o=r[:,3:6];u=r[:,6:]
 yt=z[5]+z[7]*t
 x0=o[:,0]+u[:,0]*(yt-o[:,1])/np.minimum(-.1,u[:,1]);zw=o[:,2]+u[:,2]*(yt-o[:,1])/np.minimum(-.1,u[:,1])
 b.extend(np.c_[t[w],height[w],zw[w]-height[w],x0[w]-z[4]-z[6]*t[w],z[4]-h[1]+0*t[w]])
b=np.array(b)
for mask in [b[:,1]<.14,b[:,1]>.19,abs(b[:,2])>.07]:
 print(mask.sum(),np.percentile(b[mask],[10,50,90],axis=0).round(3))
