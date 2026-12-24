import numpy as np,json,sys
def load(k):return np.load(k+'-case0.4_0.8.npy').astype(float)
def ci(d):
 x=d.astype(float)
 return [round(y,4) for y in (x.mean(),1.96*x.std(ddof=1)/np.sqrt(len(x)))]
def metrics(a):
 b=a[:,1]
 return dict(mean=b.mean(),n10=int((b>=10).sum()),n100=int((b>=100).sum()),clean=int(((b>=100)&(a[:,23]==0)).sum()),high=int(a[:,3].sum()),edge=100*a[:,23].sum()/a[:,16].sum(),avg_extent=1000*a[:,17].sum()/a[:,16].sum(),good=100*a[:,2].sum()/b.sum())
names=sys.argv[1:] or ['v5','start','best','final']
a={k:load(k) for k in names}
b=a['start']
joint=np.logical_and.reduce([x[:,1]==100 for x in a.values()])
res={'common':int(joint.sum())}
def pair(x,y):
 return [round(float(z),5) for z in [np.median(x),np.median(y),np.median(100*(y/x-1)),100*(np.mean(y*y)/np.mean(x*x))**.5-100]]
for k,x in a.items():
 assert np.array_equal(x[:,[15,24,25]],b[:,[15,24,25]]) and np.isfinite(x).all()
 d=(x[:,1]==100)*1.-(b[:,1]==100)
 res[k]=dict(metrics(x),diff=ci(x[:,1]-b[:,1]),diff_pp=ci(d*100),won=int((d>0).sum()),lost=int((d<0).sum()),rms={n:pair(b[joint,i],x[joint,i]) for i,n in zip([10,11,12,*range(26,34)],['M','F','jerk','J1','J2','J3','M58','F58','J4acc','Z','J2acc'])})
print(json.dumps(res,indent=1))
