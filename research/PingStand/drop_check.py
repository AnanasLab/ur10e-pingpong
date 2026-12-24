"""Timing crosscheck and offline forecast. The contact windows are annotated offline."""
from restitution import *
from scipy.optimize import brentq
sys.path.insert(0,str(Path('../PingFlight').resolve()))
from forecast_flight import packet

def arc_speed(duration,k=.12):
    # up then down to equal height, dz defined in restitution.py
    return brentq(lambda w:dz(w,duration,k),0.001,6.)
def packets(a,c,views=(0,1,2),lag=(.07,.07,.07),action=.07):
    allr=[]
    for j in views:
        ids=np.flatnonzero(ok[j]&(tt[j]>=a)&(tt[j]<c))
        allr.extend([tt[j][k]-lag[j],j,*O[j],*V[j][k],tt[j][k]] for k in ids)
    if not allr:return None
    r=np.array(allr)
    r=r[np.argsort(r[:,-1])]
    return packet(r,now=c,action_lag=action)
if __name__=='__main__':
    records=[]
    for a,b1,c in zip(initial[1:4],second,third):
        p,r,s=[solve_contact(i) for i in (a,b1,c)]
        duration=r['time']-p['time'];next_duration=s['time']-r['time']
        v=arc_speed(duration)
        e=v/p['before']
        v2=arc_speed(next_duration)
        e2=v2/(v/np.sqrt(1+.12*v**2/9.81))
        print('TOF',round(duration,4),round(next_duration,4),'e1',round(e,3),'e2',round(e2,3))
        rec=dict(time=p['time'],flight_s=duration,second_flight_s=next_duration,e1_tof_out=e,e2_tof=e2,forecast=[])
        for mode,views,lag in [('all',(0,1,2),(.070,)*3),('sides',(1,2),(.070,)*3),('sim',(0,1,2),(.070,.0673,.0805))]:
            # Sample predictions issued 100ms before the observed return under a 70ms average observation lag.
            now=r['time']-.070-.100
            pred=packets(p['time']+.018,now,views,lag)
            data=dict(mode=mode,ok=pred is not None)
            if pred:
                data.update(dt_ms=1000*(pred['return_time']-(r['time']-.07)),err_xy_mm=np.linalg.norm(pred['return_xy']*1000-r['point_mm'][:2]),n=pred['counts'])
            rec['forecast'].append(data)
            print(data)
        records.append(rec)
    (d/'checks.json').write_text(json.dumps(records,indent=2,default=lambda x:x.tolist()))
