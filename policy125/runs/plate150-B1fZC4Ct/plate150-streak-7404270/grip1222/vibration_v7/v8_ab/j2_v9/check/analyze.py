import numpy as np
keys=['free_best','step000500','step001000','final']
a=[np.load(k+'-audit.npy').astype(float) for k in keys]
j=(a[0][:,1]==100)&(a[-1][:,1]==100)
for k,x in zip(keys,a):
 t=np.load(k+'-data.npz')
 w=t['w']
 d=x[:,34:]
 print(k,'diff',sum(x[:,1]!=t['x'][:,1]),np.abs(w[:,86]-d[:,10]).max(),'total',d[:,:3].sum(1).mean(),'mean per step',d[:,:3].sum()/d[:,3:6].sum(),'p95',np.percentile(d[:,10],95),'r',x[:,6].mean())
 print('common',j.sum(),np.round(d[j].mean(0),4),'ret',x[j,6].mean(),'paid',d[j,:3].sum(1).mean(),'median',np.median(d[j,:3].sum(1)))
