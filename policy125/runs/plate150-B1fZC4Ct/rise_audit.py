from fusion import *
for i in range(1,7):
 s=np.load('frames/seq%d.npz'%i);b=np.load('frames/boxes%d.npy'%i)[:,:,0];a=np.load('frames/labels%d.npz'%i)
 tr=Tracker()
 found=None;last=None
 for k in np.argsort(s['ready']):
    res=tr.push(s['stamp'][k],s['miss'][k],b[k])
    if not res or not tr.fall:continue
    t,p,_=res
    if last:
        dt=t-last[0];dz=p[2]-last[1][2]
        if 0<dt<.05 and dz>.01 and dz/dt>.6:
            cmd=np.ceil((np.ceil(s['ready'][k]*60)/60+DELAY[k%len(DELAY)])/.008)*.008
            found=(cmd,t);break
    last=(t,p)
 print(i,'ms cue, capture w.r.t. contact', np.round((np.array(found)-a['impact'])*1000,1) if found else None)
