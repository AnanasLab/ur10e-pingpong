"""Fit a continuous two-arc trajectory to asynchronous calibrated bearings. SI."""
from inspect_flight import *
from scipy.optimize import least_squares
from scipy.special import expit
import json
O=[];V=[]
for j in range(3):
    a,z=rays(j,uv[j]); O.append(a);V.append(z)
O=np.array(O)
# Host arrival times of observed local extrema; centres of fitting windows only.
initial=[10.257,22.38,28.334,42.0,46.10]
second=[22.838,28.828,42.484]
third=[23.141,29.195,42.819]
g=9.81
def dz(v,t,k):
    if not k:return v*t-.5*g*t*t
    f=np.sqrt(g*k)
    if v<0:
        phi=np.arctanh(-v*np.sqrt(k/g))
        return np.log(np.cosh(phi)/np.cosh(phi+t*f))/k
    phi=np.arctan(v*np.sqrt(k/g))
    angle=phi-t*f
    return (np.log(np.cos(np.maximum(angle,0))/np.cos(phi))-np.log(np.cosh(np.minimum(angle,0))))/k
def solve_contact(c,pre=.15,post=.15,views=(1,2),k=.12,gap=.010,clock=(0.,0.,0.)):
    if c==initial[0]:
        pre=min(pre,.092);post=min(post,.092)
        if views==(1,2):views=(0,2)
    if c in third:pre=min(pre,.105);post=min(post,.105)
    rows=[]
    for j in views:
        dt=tt[j]+clock[j]-c
        ix=np.flatnonzero(ok[j]&(dt>=-pre)&(dt<=post)&(np.abs(dt)>gap))
        rows.extend((dt[i],j,V[j][i]) for i in ix)
    u=np.array([a[0] for a in rows]);ii=np.array([a[1] for a in rows]);v=np.array([a[2] for a in rows])
    if any(min(((u<0)&(ii==j)).sum(),((u>0)&(ii==j)).sum())<2 for j in views):return None
    def residual(x):
        tau=x[0];d=u-tau
        p=np.tile(x[1:4],(len(u),1))
        for mask,m in [(d<0,4),(d>=0,7)]:
            p[mask,:2]+=d[mask,None]*x[m:m+2]
            p[mask,2]+=dz(x[m+2],d[mask],k)
        diff=p-O[ii]
        return (diff-v*np.sum(v*diff,axis=1)[:,None]).ravel()
    x0=np.array([0.,.02,.04,.02,0.,0.,-2.,0.,0.,1.6])
    fit=least_squares(residual,x0,loss='soft_l1',f_scale=.0025,bounds=([-.024,-.20,-.20,-.04,-2,-2,-7,-2,-2,.1],[.024,.20,.20,.08,2,2,-.1,2,2,6.]))
    x=fit.x
    return dict(time=c+x[0],point_mm=x[1:4]*1000,before=-x[6],after=x[9],e=-x[9]/x[6],
        v_in=x[4:7],v_out=x[7:10],samples=[int(sum(u<0)),int(sum(u>0))],median_resid_mm=1000*np.median(np.linalg.norm(fit.fun.reshape(-1,3),axis=1)))
if __name__=='__main__':
    data=[]
    for i,c in enumerate(initial+second+third):
        a=solve_contact(c)
        if a is None:print(c,'missing');continue
        print(round(a['time'],4),a['samples'],'xyz',np.round(a['point_mm'],1),'v',np.round(a['v_in'],3),np.round(a['v_out'],3),'e %.3f'%a['e'],'err %.2f'%a['median_resid_mm'])
        tests=[]
        for args in [dict(pre=.10,post=.10),dict(pre=.125,post=.125),dict(gap=.018),dict(k=0),dict(k=.20),dict(views=(0,1,2)),dict(clock=(0,0,-.003)),dict(clock=(0,0,.003))]:
            f=solve_contact(c,**args)
            tests.append(None if f is None else round(f['e'],4))
        print('variants',tests)
        data.append(dict(window_center=c,fit=a,sensitivity=tests))
    (d/'impacts.json').write_text(json.dumps(data,indent=2,default=lambda x:x.tolist()))
