import numpy as np
def load(cap):
 a=np.load('run%d.npz'%cap);x=a['x'];w=a['w'];c=w[:,100:].reshape(len(x),-1,10);return x,w,c,x[:,1].astype(int)
def q(x):return np.round(np.percentile(x,[5,50,95],axis=0),3)
x,w,c,b=load(100)
for k in [0,1]:
 r=w[:,32*k:32*k+32];p=x[:,34+k];print('check',abs(r[:,31]-p).max(),abs(r[:,18:24].sum(1)-p).max())
 for label,j in [('all',p>=0),('top',p>=np.percentile(p,95)),('top1',p>=np.percentile(p,99)),('win', (p>=np.percentile(p,95))&(b==100))]:
  z=r[j];h=z[:,3].astype(int);i=np.arange(len(z));cc=c[j];pr=cc[i,np.maximum(0,h-1)];nx=cc[i,np.minimum(h,103)]; ok=nx[:,0]>0
  print(k,label,len(z),'p',q(p[j]),'pre1',sum(z[:,2]==0),'hits',np.histogram(z[:,2],[0,1,2,5,10,101])[0],'won',sum(b[j]==100),'t',q(z[:,1]),'since',q(z[:,0]-pr[:,0]),'to',sum(ok),q((nx[:,0]-z[:,0])[ok]) if ok.any() else '-','dom',np.bincount(z[:,18:24].argmax(1),minlength=6),'pct',np.round(100*(z[:,18:24]/p[j,None]).mean(0),1),'last',sum(w[j,72]-z[:,0]<.25),'age',q(z[:,6]),'prXY',q(abs(pr[:,1:3]).max(1)*1e3),'nextXY',q(abs(nx[ok,1:3]).max(1)*1e3) if ok.any() else '-')
 print('phase',q(w[:,64+k*4:67+k*4]))
 print('max',p.argmax(),p.max(),r[p.argmax(),:24])
x,w,c,b=load(1000)
print('n',b.mean(),sum(b==1000),'falls',w[:,73].sum(),'active',x[:,8].sum(),'hist',np.histogram(b,[0,1,2,3,5,10,25,50,100,200,500,1000,1001])[0])
print('fail unique',np.unique(b[b<1000],return_counts=True))
print('phase',q(w[b==1000,64:72]),'edge',x[:,23].sum()/x[:,16].sum(),'all25',x[:,2].sum()/b.sum())
for j in [(b==0),(b>0)&(b<10),(b>=10)&(b<1000),b==1000]:
 if not j.any():continue
 ii=np.flatnonzero(j);last=c[ii,np.minimum(x[j,14].astype(int)-1,1003)]
 print('group',len(ii),'no impact',sum(x[j,14]==0),'passive rim',sum(c[j,0,3]),'last rim',sum(last[:,3]),'passive extent',q(abs(c[j,0,1:3]).max(1)*1e3),'last extent',q(abs(last[:,1:3]).max(1)*1e3),'passive lat',q(np.linalg.norm(c[j,0,4:6],axis=1)),'last lat',q(np.linalg.norm(last[:,4:6],axis=1)),'active',x[j,8].sum(),'z',q(w[j,74]),'e',q(x[j,24]))
