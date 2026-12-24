import numpy as np
keys=['free_best','step001000','final']
a=[np.load(k+'-parts.npy').astype(float) for k in keys]
j=(a[0][:,1]==100)&(a[-1][:,1]==100)
for k,x in zip(keys,a):
 d=x[:,34:]
 p=d[j,:3].sum(1)
 print(k,'common',j.sum(),np.round(d[j].mean(0),4),'ret',x[j,6].mean(),'paid',p.mean(),'percentiles',np.percentile(p,[50,90,95,99,100]),'top1%',np.sort(p)[-73:].sum()/p.sum(), 'balance', (d[j,6]-d[j,7]+d[j,8]-d[j,9]-p-d[j,14:17].sum(1)+d[j,17]-d[j,18]-x[j,6]).mean())
 print('mean all',d[:,:3].sum(1).mean(),x[:,6].mean(),'median',np.median(d[:,:3].sum(1)))
