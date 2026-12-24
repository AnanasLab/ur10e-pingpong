from fit import *
kernel=np.array(json.loads((root/'sim/drive.json').read_text())['weights'])
replays=json.loads((root.parent/'PingBridge/trials.json').read_text())
def seriesdata():
    records={}
    for f in sorted(raw.glob("series-*/*-trial-*.json")):
        if f.name.count('.')!=1:continue
        d=json.loads(f.read_text())
        if not (d.get('summary',{}).get('hardware') and d['summary']['stopped'] and d['log']):continue
        trial=int(f.stem.split('-')[-1])
        t,q,u,v=samples(d['log'])
        times=[r['t']+r['track'][8] for r in replays[trial-1] if r['track'][10]]
        hit=times[-1]+.25
        assert {r['seq'] for r in d['log']}<={item[3] for item in d['rtde']}
        z,dz=zvals(q,v)
        stats=dict(trial=trial,hit=hit,peak_tcp=d['summary']['peak']*1000,peak_mm_s=dz.max()*1000,
            acc=savgol_filter(dz,7,2,deriv=1,delta=dt).max(),at_hit_mm_s=np.interp(hit,t,dz)*1000,swing=np.ptp(z)*1000)
        for name,w in [('fitted',kernel),('legacy',np.eye(len(kernel))[8])]:
            y,dy=zvals(*predict((t,q,u,v),w))
            stats[name]=dict(vz_rmse_mm_s=1000*rms((dz-dy)[t>=.25]),z_rmse_mm=1000*rms((z-y)[t>=.25]),peak=dy.max()*1000,hit=np.interp(hit,t,dy)*1000)
        records[str(f.relative_to(raw))]=stats
    return records
if __name__=='__main__':
    records=seriesdata()
    print(json.dumps(records,indent=1))
    (root/'independent.json').write_text(json.dumps(records,indent=2))
