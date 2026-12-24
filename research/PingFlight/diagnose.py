"""Counterfactuals for error attribution only. Oracle image centres are not provided to the RGB evaluation."""
from score import *
def ideal(d,i,tilt,subset):
    a=d['a'];pack=[]
    for j in range(3):
        r=d['data']
        w,h=MODES['fast'][int(j!=0)]
        r=r[(r[:,2]==j)&(r[:,3]==w)&(r[:,5]==3)]
        if subset:r=r[np.isfinite(r[:,6])]
        if not len(r):continue
        T=d['T'][j]; R=T[:3,:3]
        if j and tilt:
            t=np.deg2rad(tilt);c=np.cos(t);s=np.sin(t)
            R=R@np.array([[1,0,0],[0,c,-s],[0,s,c]])
        s=r[:,1]
        p=np.array([np.interp(s,a[:,0],a[:,q]) for q in (1,2,3)]).T
        X=p-T[:3,3]
        b=X/np.linalg.norm(X,axis=1,keepdims=True)
        k,D=lens(j,(w,h))
        img=X@R
        uv=cv.projectPoints(img,np.zeros(3),np.zeros(3),k,D)[0].reshape(-1,2)
        margin=(.02*k[0,0]/img[:,2])[:,None]
        keep=np.ones(len(s),dtype=bool) if subset else np.all((uv>margin)&(uv+margin<[w,h]),axis=1)
        rng=np.random.default_rng([11,i,j])
        base=[70,67.3,80.5][j]+rng.uniform(-15,15)
        idx=r[:,0].astype(int)//3
        arrival=s+(base+rng.uniform(-25,25,128)[idx])*.001
        pack.append(np.c_[s,r[:,2],np.tile(T[:3,3],(len(r),1)),b,arrival][keep])
    return np.concatenate(pack) if pack else np.zeros((0,9))
def read(folder,i,m):
    with np.load(f'{folder}/{i}-{m}.npz') as d:return dict(d)
def run(folder='rays',prefix=''):
    rows=[]
    for m,(kind,h) in enumerate(CASES):
        trial=[read(folder,i,m) for i in range(24)]
        for test in ['rgb','perfect_same','perfect_visible','perfect_tilt12','perfect_tilt20']:
            q=[];age=[]
            for i,d in enumerate(trial):
                a=d['a'];hit=a[-1,0];lead=.15 if kind=='arc' else .10
                now=np.floor((hit-lead)/.008)*.008
                if test=='rgb':rr=get_rays(d,i,'fast')
                else:rr=ideal(d,i,{'perfect_tilt12':12,'perfect_tilt20':20}.get(test,0),test=='perfect_same')
                usable=rr[rr[:,-1]<=now]
                if len(usable):age.append(1000*(now-max(usable[:,0])))
                pred=packet(rr,now)
                if pred is None:continue
                q.append([1000*np.linalg.norm(pred['return_xy']-a[-1,1:3]),1000*abs(pred['return_time']-hit)])
            q=np.asarray(q).reshape(-1,2)
            row=dict(kind=kind,h_cm=round(h*100),test=test,pred=len(q),within=int((q<15).all(axis=1).sum()),
               age_of_latest_available_ms=round(float(np.median(age)),1) if age else '',
               xy_mm=round(float(np.median(q[:,0])),3) if len(q) else '',time_ms=round(float(np.median(q[:,1])),3) if len(q) else '')
            rows.append(row)
    save(prefix+'diagnosis.csv',rows)
if __name__=='__main__':run('contrast_rays','contrast_') if '--contrast' in sys.argv else run()
