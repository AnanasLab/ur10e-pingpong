import numpy as np, json
from pathlib import Path
names=['v5','start','best','final']
def trace(k):return np.load(k+'-wave.npy',mmap_mode='r')
ix=np.logical_and.reduce([(np.load(k+'-case0.4_0.8.npy')[:,1]==100)&np.isfinite(trace(k)[:,-1,0]) for k in names])
print('shared FFT',ix.sum())
N=1000
w=np.hanning(N)[None,:,None]
f=np.fft.rfftfreq(N,1/125)
def power(k):
 x=trace(k)
 r=[]
 for i in np.array_split(np.flatnonzero(ix),32):
  y=x[i,125:1125,:]
  p=abs(np.fft.rfft((y-y.mean(1,keepdims=True))*w,axis=1))**2*2/(N*(w*w).sum())
  r.append(np.stack([p[:,:,0],p[:,:,1],p[:,:,2:5].sum(2),p[:,:,5]],-1)[:,:161].astype('f'))
 return np.concatenate(r)
output={}
for k in names:
 p=power(k)
 assert np.isfinite(p).all()
 output[k]=np.sqrt(p.mean(0)).tolist()
 for l,h in [(1.5,2.6),(3,5),(5,8.01),(5.5,6.51),(7.25,8.01),(8.1,15)]:
  z=np.sqrt(p[:,(f[:161]>=l)&(f[:161]<h),:].sum(1))
  print(k,l,h,np.round(np.median(z,axis=0),4))
Path('spectra.json').write_text(json.dumps(output))
