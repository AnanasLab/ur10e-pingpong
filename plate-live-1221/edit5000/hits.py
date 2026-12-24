import numpy as np
from scipy.signal import find_peaks
f='logs/real-1798120806652081652/'
a=np.fromfile(f+'detections.bin').reshape(-1,19)
start=float(open(f+'right.csv').readlines()[1].split(',')[2])
def hits(j):
 t=a[:,1+j]-start
 y=a[:,5+j*5];ok=a[:,8+j*5]>.5
 b=np.arange(0,t[-1],1/60);v=np.interp(b,t[ok],y[ok])
 v=np.convolve(np.pad(v,2,mode="edge"),np.ones(5)/5,"valid")
 pk=find_peaks(v,distance=17,prominence=40)[0]
 return np.array([t[i] for k in pk for lo,hi in [np.searchsorted(t,b[k]+np.array([-.06,.06]))] for i in [lo+np.argmax(np.where(ok[lo:hi],y[lo:hi],-1))]])
l,r=hits(1),hits(2)
print(len(l),len(r), r[:5],r[-5:], np.percentile(abs(l-r),[50,95,100]))
assert len(l)==len(r)==5222 and np.diff(r).min()>.35
np.savetxt('edit5000/hits.txt',r,fmt='%.8f')
