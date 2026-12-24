from pathlib import Path
import json,sys,numpy as np
from scipy.optimize import least_squares
sys.path.insert(0,str(Path('../PingStand').resolve()))
from review import rays
rows=[json.loads(r) for r in Path(sys.argv[1]).read_text().splitlines()]
print('rows',len(rows),'launches', [round(r['t'],3) for r in rows if r['launch']])
tt=[];uv=[];ok=[]
for j in range(3):
 a=np.array([[ts,u,v,c,valid,(r['end']-ts)*1000,pad] for r in rows for i,ts,u,v,c,pad,valid in r['items'] if i==j])
 tt.append(a[:,0]);uv.append(a[:,1:3]);ok.append(a[:,4]>0)
 print(j,len(a),'valid',sum(ok[j]),'fps',len(a)/rows[-1]['t'],'proc',np.round(np.percentile(a[:,5],[50,95]),1),'pad',sum(a[:,6]>.5))
 v=a[ok[j]]
 if len(v):print('groups',[(round(s[0,0],2),round(s[-1,0],2),len(s)) for s in np.split(v,np.where(np.diff(v[:,0])>.35)[0]+1) if len(s)>4][:30])
print('commands',sum('cmd' in r for r in rows))
O=[];V=[]
for j in range(3):
    a,z=rays(j,uv[j]); O.append(a);V.append(z)
O=np.array(O)
# Host arrival times of observed local extrema; centres of fitting windows only.
initial=[33.849,38.08,45.702,51.218,59.446]
second=[34.32,38.55,46.187,51.688,59.90]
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
    if False:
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
launches=[r['t'] for r in rows if r['launch']]
for start in launches:
 end=min([e for e in launches if e>start]+[start+.72])
 window=[r for r in rows if start<=r['t']<end and 'cmd'in r]
 print('START',round(start,3),'n',len(window),'vz',round(max(r['cmd'][2] for r in window),3))
 print([(round(r['t'],3),np.round(np.array(r['xy'])*1000).astype(int).tolist(),round(r['t']+r['eta']+.07,3)) for r in window[::4] if r['valid']])
for i,start in enumerate(launches):
 if i and start-launches[i-1]<1.5:continue
 ix=np.flatnonzero(ok[1]&(tt[1]>start-.21)&(tt[1]<start+.65))
 print(start,' '.join('%0.3f=%d'%(tt[1][a],uv[1][a,1]) for a in ix[::2]))
sys.path.insert(0,str(Path('../PingFlight').resolve()))
from forecast_flight import packet
results=[]
for a,b in zip(initial,second):
 first=solve_contact(a); target=solve_contact(b)
 stamp=target['time']-.07
 group=[r for r in rows if r['t']>a and r['t']<stamp and r['valid']]
 start=group[0]['t']
 print('FIT',round(first['time'],4),round(first['e'],3),round(target['time'],4),np.round(target['point_mm'],2),round(target['median_resid_mm'],2),round((stamp-start)*1000))
 rr=[]
 for ms in [None,200,150,100]:
    options=[r for r in group if ms is None or r['end']<=stamp-ms*.001]
    if not options:continue
    r=options[0] if ms is None else options[-1]
    err=lambda xy:float(np.linalg.norm(np.array(xy)*1000-target['point_mm'][:2]))
    rays_in=[]
    for line in rows:
        if line['t']>r['t']:break
        for j,ts,u,v,c,pad,valid in line['items']:
            if valid and ts>=start-.032:
                o,d=rays(j,[u,v])
                rays_in.append([ts-.07,j,*o,*d[0],line['t']])
    alt=packet(np.array(rays_in),now=r['t']) if rays_in else None
    metrics=dict(horizon=ms,lead=round((stamp-r['end'])*1000,1),error=round(err(r['xy']),2),dt=round((r['t']+r['eta']-stamp)*1000,1),alt=round(err(alt['return_xy']),2) if alt else None,cmd=r['cmd'])
    print(list(metrics.values())[:-1]);rr.append(metrics)
 results.append(dict(first=first,second=target,forecast=rr))
Path('metrics.json').write_text(json.dumps(results,default=lambda v:v.tolist(),indent=2))
for rec in results:
 a=rec['first']['time']; b=rec['second']['time']-.070
 g=[r for r in rows if a<r['t']<b and r['valid']]
 r=next(r for r in g if r['t']>=g[0]['t']+.120)
 rec['after_120_ms']=dict(lead_ms=(b-r['end'])*1000,error_mm=np.linalg.norm(np.array(r['xy'])*1000-rec['second']['point_mm'][:2]),first_vx=g[0]['cmd'][0],predicted_xy_mm=np.array(r['xy'])*1000)
Path('metrics.json').write_text(json.dumps(results,default=lambda v:v.tolist(),indent=2))
