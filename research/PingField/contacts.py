"""Independent, acausal reconstruction from the two fixed cameras. Times in the session clock."""
from field import *
from scipy.optimize import least_squares
# Paired local peaks of downward image coordinate, visually checked against neighbouring samples.
seeds=[[5.604,6.008,6.326,6.561],[4.699,5.068,5.353,5.604,5.805,5.990,6.174],[6.463,6.949,7.318,7.603,7.838,8.039]]
def contact(run,c,w=.120,lag=(.070,.070),k=.105):
    ts=[];origins=[];v=[]
    for j in (1,2):
        d=run.dets[j]
        d=d[np.abs(d[:,1]-.07-c)<w]
        o,ray=rays(j,d[:,2:4])
        origins.extend([o]*len(d));v.extend(ray)
        ts.extend(d[:,1]-lag[j-1])
    ts=np.array(ts);v=np.array(v);origins=np.array(origins)
    def residual(x):
        delta=ts-x[0]
        vel=x[4:7]+(x[7:10]-x[4:7])*(delta>=0)[:,None]
        g=np.array([0.,0.,-9.81])
        mid=vel+.5*g*delta[:,None]
        b=g-k*mid*np.linalg.norm(mid,axis=1,keepdims=True)
        p=x[1:4]+vel*delta[:,None]+.5*b*delta[:,None]**2
        d=p-origins
        return (d-v*(d*v).sum(1,keepdims=True)).ravel()
    x0=np.r_[c,0,.04,.02,0.,0.,-2.,0.,0.,1.55]
    res=least_squares(residual,x0,loss='soft_l1',f_scale=.002,bounds=([c-.033,-.25,-.25,-.07,-3,-3,-6,-3,-3,.05],[c+.033,.25,.25,.13,3,3,-.05,3,3,6]))
    x=res.x
    t=x[0];offset=x[1:4]-run.pose(t);norm=run.norm(t)
    vrel=run.vel(t)
    vz=(vrel[:3]+np.cross(vrel[3:],offset))@norm
    tang=offset-(offset@norm)*norm
    e=((x[7:10]@norm)-vz)/(vz-x[4:7]@norm)
    return dict(t=t,p=x[1:4],v_in=x[4:7],v_out=x[7:10],rad=np.linalg.norm(tang),nz=offset@norm,up=vz,centre=run.pose(t),normal=norm,e=e,
        residual=np.median(np.linalg.norm(res.fun.reshape(-1,3),axis=1)),samples=len(ts))
def get(i,r,lag=(.070,.070)):
    return [contact(r,c,min(.13,.43*min(abs(c-q) for q in seeds[i] if q!=c)),lag) for c in seeds[i]]
if __name__=='__main__':
 all_runs=[]
 for i,p in enumerate(paths[1:]):
    r=Run(p)
    contacts=get(i,r)
    print(p.name,'contact t   xy,z      paddle    r  nz | in  out  up  e   resid  n    timing err  valid')
    for j,b in enumerate(contacts):
        t=b['t']
        if j in r.pred:
            pred=r.pred[j][-1]
            b['error']=pred-t
            b['valid']=len(r.pred[j])
            b['pred_xy']=r.track[(r.ft==j)&(r.track[:,10]>0)][-1,6:8]
        print(j,round(t,4), (1000*b['p']).round().astype(int), (1000*b['centre']).round().astype(int), '%4d %2d | %.2f %.2f %3d %.2f %.1f %2d'%(1000*b['rad'],1000*b['nz'],-b['v_in'][2],b['v_out'][2],1000*b['up'],b['e'],1000*b['residual'],b['samples']),'%4.1f %2d'%(b.get('error',0)*1000,b.get('valid',0)))
    print('heights',np.round([c['v_out'][2]**2/19.62*100 for c in contacts],2))
    all_runs.append(contacts)
 Path('contacts.json').write_text(json.dumps(all_runs,indent=2,default=lambda v:v.tolist()))
