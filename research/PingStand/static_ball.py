"""Cross-view consistency for a stationary ball; timestamps are host arrivals."""
from review import *
def report(d):
    ts=[]; xy=[]
    for j,(x,y,s) in enumerate(windows):
        t=np.load(d/f'time{j}.npy')[:,0];ts.append(t)
        ball=np.load(d/f'box{j}.npy')[:,0]; a=ball[:,:2]; half=ball[:,2:4]*.5
        good=(ball[:,4]>=.25)&((a-half).min(1)>1.5)&((a+half).max(1)<s-1.5)
        p=a+[x-.5,y-.5];p[~good]=np.nan;xy.append(p)
    ids=[np.abs(c[:,None]-ts[0]).argmin(0) for c in ts]
    dt=np.ptp([c[i] for c,i in zip(ts,ids)],0)
    pts=np.stack([v[i] for v,i in zip(xy,ids)],axis=1)
    pts=pts[(dt<=.015)&np.isfinite(pts).all((1,2))]
    if len(pts)==0:raise ValueError('No valid triplet')
    report=dict(n=len(pts),origin='Nominal pad center in arm.json. Base frame axes.',camera_order=['wrist','left','right'])
    paired=[]
    for views in [(0,1,2),(0,1),(0,2),(1,2)]:
        P,R=map(lambda a:1000*np.asarray(a),zip(*(solve({j:u[j] for j in views}) for u in pts)))
        rec=dict(median_mm=np.median(P,0),sd_mm=np.std(P,0),p95_radius_mm=np.percentile(np.linalg.norm(P-np.median(P,0),axis=1),95),median_ray_residual_mm=np.median(R,0))
        if len(views)==2:
            paired.append(P)
            rec.update(median_gap_mm=np.median(R.sum(1)),max_gap_mm=np.max(R.sum(1)),pass_12_mm=np.sum(R.sum(1)<12))
        report[''.join(map(str,views))]=rec
    spread=np.max([np.linalg.norm(a-b,axis=1) for a,b in itertools.combinations(paired,2)],axis=0)
    report['median_max_pair_disagreement_mm']=float(np.median(spread))
    payload=json.dumps(report,indent=2,default=lambda a:a.tolist())
    print(payload);(d/'static.json').write_text(payload+'\n')
if __name__=='__main__':report(Path(sys.argv[1]))
