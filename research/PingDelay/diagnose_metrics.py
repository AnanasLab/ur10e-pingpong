import numpy as np, csv
from pathlib import Path
from analyse import rows,same
from design import schedules,N

def score(d):
    h=d['h']
    return int(len(h)==19 and np.all(abs(h[-5:]-.30)<=.05))

def episode(d):
    a=d['a'];e=d['events'];t=e[:,0];p=d['pred'];obs=d['obs'].reshape(-1,4)
    k=np.rint(t/.008).astype(int)
    offsets=(e[:,1:3]-a[k,7:9])*1000
    gt=np.stack([np.interp(obs[:,0],a[:,0],a[:,j]) for j in (1,2,3)],axis=1)
    xy=abs(obs[:,:2+1][:,1:3]-gt[:,:2])*1000
    errors=[]
    for s,u,H in zip(t,t[1:],d['h']):
        pred=p[(p[:,0]>s)&(p[:,0]<u)&(abs(p[:,2]-s)<.055)]
        if len(pred) and H>=.25:errors.append((pred[0,3]-u)*1000)
    # Last descending intersection of the sphere bottom with the extended paddle plane.
    gap=np.sum((a[:,1:4]-a[:,7:10])*a[:,10:13],axis=1)-.020
    passing=(a[:-1,0]>t[-1]+.075)&(gap[:-1]>=0)&(gap[1:]<0)
    b=np.flatnonzero(passing)
    cross=np.zeros(2)*np.nan
    if len(b):
        l=b[0];f=gap[l]/(gap[l]-gap[l+1])
        sample=(1-f)*a[l]+f*a[l+1]
        cross=(sample[1:3]-sample[7:9])*1e3
    maxx,maxy=abs(offsets).max(0)
    return dict(id=int(d['trial_id']),success=score(d),hits=len(t),stop=str(d['stop']),
                max_x_mm=maxx,max_y_mm=maxy,final_x_mm=offsets[-1,0],final_y_mm=offsets[-1,1],
                crossing_x_mm=cross[0],crossing_y_mm=cross[1],
                h_before_end_cm=d['h'][-1]*100,
                p95_obs_x_mm=np.percentile(xy[:,0],95),p95_obs_y_mm=np.percentile(xy[:,1],95),
                median_return_err_ms=np.median(abs(np.array(errors))) if errors else '',
                max_grip_delta_mm=np.linalg.norm(a[:,25:28],axis=1).max()*1e3,
                held=a[1:,29].mean(),blocked=a[:,28].sum())
def main():
    results=[];paired=[]
    for j in range(N):
        with np.load(f'sweep/random/{j}.npz') as d:r=episode(d)
        results.append(r)
        if r['success']:continue
        row={'id':j,'random':0}
        for kind in ('fixed','camera_only','command_only','ideal_y'):
            path='sweep' if kind=='fixed' else 'diagnosis'
            with np.load(f'{path}/{kind}/{j}.npz') as z:
                row[kind]=score(z)
                row[kind+'_hits']=len(z['events'])
                if kind!='fixed':
                    ca,cu,*_=schedules(j,'random')
                    for key,fn in [('cam_arrival',ca),('cmd_arrival',cu)]:
                        times=z[key]
                        fixed=(kind,key) in (('camera_only','cmd_arrival'),('command_only','cam_arrival'))
                        same(times[:,1]-times[:,0],[70 if fixed else fn(i,t) for i,t in enumerate(times[:,0])])
                    a=z['a'];tm=z['events'][:,0]
                    same(z['h'],[a[(a[:,0]>=s)&(a[:,0]<u),3].max()-.02-a[round(s/.008),9] for s,u in zip(tm,tm[1:])])
        paired.append(row)
    rows('sweep/errors.csv',results);rows('diagnosis/rescue.csv',paired)
    print('recovered',[(k,sum(p[k] for p in paired)) for k in ('fixed','camera_only','command_only','ideal_y')])
    for ok in (0,1):
        part=[r for r in results if r['success']==ok]
        print(ok, {k:round(np.median([r[k] for r in part]),3) for k in ('max_x_mm','max_y_mm','p95_obs_x_mm','p95_obs_y_mm','max_grip_delta_mm','held')})
if __name__=='__main__':main()
