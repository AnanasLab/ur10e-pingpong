from collision import *
from zone import selected,high
from low import sidepoints
import csv
p,q,r,o=selected()
def check():
    run=np.load('demo.npz');t=run['t']
    sel=np.minimum(np.rint(np.arange(0,t[-1,0],1/15)/.004).astype(int),len(t)-1)
    result={}
    for cam in ['left','right','shoulder_down']:
        rec=cams[cam];stream=rec['device']['stream']
        pix=[]
        for i in sel:
            w=run['q'][i];target=p+t[i,1:4]
            uv,z,K=sidepoints(target[None],cam,w)
            pix.append([*uv[0],.04*K[0,0]/z[0]])
        pix=np.array(pix)
        uv0=sidepoints(high()[0]+np.array([[0,0,.02],[0,0,.11]]),cam,high()[1])[0]
        print(cam,stream,'old contact and top',uv0.round(1),'new range',pix.min(0).round(1),pix.max(0).round(1),flush=True)
        if cam=='shoulder_down':continue
        A=np.array(rec['T'])[:3,3];clearance=[]
        for i in sel:
            w=run['q'][i];target=p+t[i,1:4]
            links0,tool=bodies(w)
            parts=links0+[(n,obj(s,tool@m)) for n,s,m in gears[0]]+[(n,b) for n,b in world if not n.startswith('C2_' if cam=='left' else 'C1_')]
            dz=A-target;l=np.linalg.norm(dz);dz=dz/l
            dx=np.cross(dz,up);dx/=np.linalg.norm(dx)
            R=np.stack([dx,np.cross(dz,dx),dz],axis=1)
            sight=obj(fcl.Capsule(.003,l-.07),T(R,(A+target-.07*dz)/2))
            clearance.append(min((dist(sight,b),name) for name,b in parts))
        print('clearance',min(clearance),flush=True)
        result[stream]={'min_clearance':min(clearance),'uvd_min':pix.min(0).tolist(),'uvd_max':pix.max(0).tolist()}
    json.dump(result,open('visibility.json','w'),indent=2)
if __name__=='__main__':check()
