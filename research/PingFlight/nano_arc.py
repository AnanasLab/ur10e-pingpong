"""Forecast on an archived moving-arm video with the original packet arrival times."""
from nano_eval import *
from forecast_flight import packet
def predictions(tag):
    with open(tag+'_frames.csv') as f:rr=list(csv.DictReader(f))
    with np.load(BASE/'0.npz') as f:d=dict(f)
    configure()
    poses=d['exposures'];events=d['events'];rays=[]
    for r in rr:
        if not float(r['conf']):continue
        key=r['cam'];j=NAMES.index(key);ms=int(r['ms'])
        n=np.searchsorted(poses[:,0],ms)
        T=cameras(ctrl.poses(ctrl.target(poses[n,1:],.0285)))[key]
        intr=RIG[key];uv=(np.array([r['u'],r['v']],dtype=float)*(np.array(intr['size'])/[424,240] if j==0 else 2.)-.5)
        ray=cv.undistortPoints(uv.reshape(1,1,2),np.array(intr['K']),np.array(intr['D'])).reshape(2)
        ray=T[:3,:3]@np.r_[ray,1.];ray/=np.linalg.norm(ray)
        link=d['cam_arrival' if j==0 else key]
        arrival=link[np.searchsorted(link[:,0],ms),1]
        rays.append(np.r_[ms*.001,j,T[:3,3]-P,ray,arrival*.001,float(r['conf'])])
    rays=np.array(rays)
    rows=[]
    for thr in [.25,.10,.05,.01]:
        for k,(t,end) in enumerate(zip(events[:-1,0],events[1:,0])):
            now=np.floor((end-.150-.002)/.008)*.008+.002
            use=rays[(rays[:,0]>t)&(rays[:,0]<=now)&(rays[:,-1]>=thr),:-1]
            # Archived MuJoCo episode uses gravity alone during a free flight.
            res=packet(use,now,k=0.)
            entry=dict(test=tag,thr=thr,arc=k+1,peak_cm=d['h'][k]*100,available=int(res is not None),error_mm='',error_ms='',within=0)
            if res:
                delta=np.linalg.norm(res['return_xy']-events[k+1,1:3])*1000
                dt=abs(res['return_time']-end)*1000
                entry.update(error_mm=delta,error_ms=dt,within=int(delta<15 and dt<15))
            rows.append(entry)
        high=[q for q in rows if q['thr']==thr and q['peak_cm']>=25.]
        print(tag,thr,len(high),sum(q['available'] for q in high),sum(q['within'] for q in high))
    return rows
if __name__=='__main__':save('nano_arc.csv',predictions('nano')+predictions('nano_crop'))
