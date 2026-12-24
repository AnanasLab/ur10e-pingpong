import numpy as np, json, csv, pathlib
def summary(base,j):
    d=np.load(base+'.npz')
    n=len(d['initial']);counts=d['hits'][j,:,0].astype(int)
    peak=d['peaks'][j]
    H=d['heights'][j]
    heights=np.concatenate([H[i,6:1+c] for i,c in enumerate(counts)])
    x=d['loads'][j];m=d['motion'][j]
    rec=dict(trials=n,minimum=int(counts.min()),median=float(np.median(counts)),mean=float(counts.mean()),maximum=int(counts.max()),counts=counts.tolist(),
        hits10=int((counts>=10).sum()),hits100=int((counts>=100).sum()),
        median_cm=float(100*np.median(heights)) if heights.size else None,
        in_target_pct=float(100*np.mean(np.abs(heights-.30)<=.05)) if heights.size else None,
        tcp_max=float(peak[:,0].max()),peak_joint_rad_s=float(peak[:,1].max()),vertical=float(m[:,0].max()),accel=float(m[:,1].max()),
        accel80=float(m[:,2].max()),plan_accel=m[:,3:9].max(0).tolist(),actual_accel=m[:,9:15].max(0).tolist(),saturated=int(x[:,6].sum()),
        tau=x[:,:6].max(0).tolist(),max_shift_mm=float(1000*d['free_grip_max'][j,:,0].max()),
        tilt_max=float(np.rad2deg(2*np.arcsin(d['free_grip_max'][j,:,1]/2)).max()))
    if pathlib.Path(base+'-lab.json').exists():
        audit=list(json.load(open(base+'-lab.json')).values())
        assert len(audit)==n
        for k in ('blocked','pinched','ticks'):rec[k]=sum(row[k] for row in audit)
        rec['contacts']=[row['contacts'] for row in audit]
    assert np.array_equal(d['initial'],np.load('primary.npz')['initial'])
    print(base,counts.min(),np.median(counts),counts.max(),rec['median_cm'],rec['in_target_pct'])
    return rec
if __name__=='__main__':
    runs={'long':3,'lab0':0,'lab1':1,'lab3':3,'primary':3,'geom':3,'vis':3,'slow':3,'gain':0,'slow135':3,'slow155':3}
    res={k:summary(k,j) for k,j in runs.items() if pathlib.Path(k+'.npz').exists()}
    print('lab3', {k:np.round(v,4) for k,v in res['lab3'].items() if k not in ('counts','contacts')})
    pathlib.Path('scores.json').write_text(json.dumps(res,indent=2))
    with open('counts.csv','w') as f:
        w=csv.writer(f);w.writerow(['trial',*res])
        for i in range(24):w.writerow([i+1,*(v['counts'][i] for v in res.values())])
