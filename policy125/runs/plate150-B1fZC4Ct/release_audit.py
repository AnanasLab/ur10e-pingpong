from winter150 import episode,FACE,ctrl,Q,WIDTH
from fusion import *
out=[]
for i in range(1,7):
 c=episode(i);s=np.load('frames/seq%d.npz'%i);b=np.load('frames/boxes%d.npy'%i)[:,:,0];a=np.load('frames/labels%d.npz'%i)
 t0=float(a['release']);end=float(a['impact']);ts=s['stamp'];ok=(b[:,:,4]>=.25)&~s['miss']
 tr=Tracker()
 pre=(ts[:,1]<t0)&(ts[:,1]>t0-.25)
 print('seed',i,'h',round(c['height'],3),'pre',ok[pre].sum(0),'pixels on hold',np.round([project(a['xyz'][0,j][None],j)[0] for j in range(3)],1).tolist())
 first=next(k for k in range(len(ts)) if ok[k,1:].all() and ts[k,1]>t0)
 for k in np.argsort(s['ready']):
    res=tr.push(ts[k],s['miss'][k],b[k])
    if tr.fall:
        r=s['ready'][k];tick=np.ceil(r*60)/60;cmd=np.ceil((tick+DELAY[k%len(DELAY)])/.008)*.008
        tf=max(ts[first,1:]);t=max(ts[k,1:])
        v=[end-t0,tf-t0,t-tf,t-t0,r-t,tick-r,cmd-tick,cmd-t0,end-cmd]
        print('flight,seen,confirm,sense,cam_det,policy,ctrl,total,lead',np.round(np.array(v)*1000,1))
        out.append(dict(seed=i,ms=(np.array(v)*1000).tolist(),k=int(k)))
        break
print('medians',np.round(np.median([r['ms'] for r in out],axis=0),2))
for j in range(3):
 h=np.arange(0,.801,.001)
 for dy in [0,-.033,.033]:
    pos=FACE+np.c_[0*h,h*0+dy,h+.020]
    px=project(pos,j)-OFF[j]
    print(j,dy,[h[np.flatnonzero(px[:,1]<pix)[0]] for pix in [0,16]])
Path('release_audit.json').write_text(json.dumps(out,indent=2))
