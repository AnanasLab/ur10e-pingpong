import csv,sys
from experiment import *
from forecast_flight import packet
def get_rays(d,i,mode,short=False,stress=False):
    T=d['T'];raw=d['data']
    pack=[]
    for j in range(3):
        w,h=MODES[mode][int(j!=0)]
        count=1 if short else 6 if j==0 and w==640 else 3
        select=(raw[:,2]==j)&(raw[:,3]==w)&(raw[:,5]==count)&np.isfinite(raw[:,6])
        r=raw[select]
        if not len(r):continue
        k,D=lens(j,(w,h));s=r[:,1]
        # Same independent jitter draw for the same camera and frame index across modes.
        rng=np.random.default_rng([11,i,j])
        center=[70,67.3,80.5][j]+rng.uniform(-15,15)
        idx=r[:,0].astype(int)//3
        arrival=s+(center+rng.uniform(-25,25,128)[idx])*.001
        if stress:
            s=s+rng.normal(0,.0015)+rng.normal(0,.0005,128)[idx]
        uv=r[:,6:8].copy()
        if stress:uv+=rng.normal(0,.45,2)+rng.normal(0,.25,(128,2))[idx]
        pt=cv.undistortPoints(uv[:,None,:],k,D).reshape(-1,2)
        b=np.c_[pt,np.ones(len(r))]@T[j,:3,:3].T
        b/=np.linalg.norm(b,axis=1)[:,None]
        pack.append(np.c_[s,r[:,2],np.tile(T[j,:3,3],(len(r),1)),b,arrival])
    return np.concatenate(pack) if pack else np.zeros((0,9))
def one(d,i,mode,short,stress,lead,mask='all'):
    rays=get_rays(d,i,mode,short,stress)
    if mask=='side':rays=rays[rays[:,1]!=0]
    a=d['a'];end=a[-1,0];now=np.floor((end-lead*.001)/.008)*.008
    # The evaluation time alone is chosen offline. No trajectory or endpoint enters packet().
    rr=packet(rays,now)
    early=(rays[:,-1]<=now)
    row=dict(release=i,mode=mode,exposure='short' if short else 'long',stress=int(stress),views=mask,lead=lead,
            hit_time_ms=end*1000,peak_cm=(max(a[:,3])-.02)*100,pos_error_mm='',vel_error_mm_s='',xy_mm='',time_ms='',age_ms='',pred=0,within=0,
            wrist=int(np.sum(early&(rays[:,1]==0))),left=int(np.sum(early&(rays[:,1]==1))),right=int(np.sum(early&(rays[:,1]==2))))
    if rr:
        delta=np.linalg.norm(rr['return_xy']-a[-1,1:3])*1.e3
        err=abs(rr['return_time']-end)*1000
        truth=np.array([np.interp(now+.070,a[:,0],a[:,j]) for j in range(1,7)])
        row.update(xy_mm=delta,time_ms=err,age_ms=rr['age']*1.e3,pred=1,within=int(delta<15 and err<15),
          pos_error_mm=1000*np.linalg.norm(truth[:3]-rr['position']),vel_error_mm_s=1000*np.linalg.norm(truth[3:]-rr['velocity']))
    return row
def save(path,items):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
def run(N=24,root='rays',prefix='',start=0):
    data=[]
    for i in range(start,start+N):
        for m,(kind,h) in enumerate(CASES):
            with np.load((root+'/%d-%d.npz')%(i,m)) as file:d=dict(file)
            assert np.allclose(d['a'],flight(i,kind,h)[0])
            for mode in MODES:
                for lead in ([100] if kind=='drop' else [150,250]):
                    for short,stress,mask in [(0,0,'all'),(1,0,'all'),(0,1,'all'),(0,0,'side')]:
                        r=one(d,i,mode,short,stress,lead,mask)
                        data.append(dict(kind=kind,height=round(h*100),**r))
    keys=['kind','height','mode','exposure','stress','views','lead']
    groups={}
    for r in data:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    tab=[]
    for key,rr in groups.items():
        s=dict(zip(keys,key));s.update(n=len(rr),pred=sum(x['pred'] for x in rr),within=sum(x['within'] for x in rr))
        for k in ['xy_mm','time_ms','age_ms','pos_error_mm','vel_error_mm_s','wrist','left','right','peak_cm','hit_time_ms']:
            values=[x[k] for x in rr if x[k]!='']
            for q in ([50,90] if k in ['xy_mm','time_ms'] else [50]):
                s[k+str(q)]=round(float(np.percentile(values,q)),2) if values else ''
        tab.append(s)
    save(prefix+'predictions.csv',data);save(prefix+'summary.csv',tab)
    for x in tab:
        if x['mode']=='fast' and not x['stress'] and x['views']=='all' and x['lead']!=250:
            print(*[str(x[k]) for k in ['kind','height','exposure','n','pred','within','xy_mm50','time_ms50','wrist50','left50','right50']])
if __name__=='__main__':
    if '--holdout' in sys.argv:run(16,'holdout','holdout_',24)
    elif '--contrast' in sys.argv:run(root='contrast_rays',prefix='contrast_')
    else:run()
