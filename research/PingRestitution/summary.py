from pathlib import Path
import json,csv,sys,hashlib
import numpy as np
read=lambda p:json.loads(Path(p).read_text())
def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def policy(path):
    z=np.load(path,allow_pickle=False)
    assert all(np.isfinite(z[k]).all() for k in z.files)
    return np.concatenate([z[k].ravel() for k in sorted(z.files)])
if __name__=='__main__':
    for folder in [Path('remote'),Path('raised/remote')]:
        if not (folder/'finished').is_file():continue
        logs=[json.loads(s) for s in (folder/'run/metrics.jsonl').read_text().splitlines()]
        for l in logs:assert l['event']!='train' or np.isfinite(l['loss'])
        vals=[r for r in logs if r['event']=='validation']
        best=max(vals,key=lambda r:r['val']['ge10']+r['val']['stable'])
        fin=logs[-1]
        assert best['update']==fin['best_update'] and fin['event']=='finished'
        w=policy(folder/'run/best.npz')
        assert np.array_equal(w,policy(folder/'run/snapshots'/('u%07d.npz'%best['update'])))
        print(folder,'updates',fin['update'],'steps',fin['steps'],'best',best['update'],'seconds',fin['elapsed_s'],'sha',digest(folder/'run/best.npz'))
        with open(folder/'gpu.csv') as f:
            vals_gpu=[float(l.split(',')[1]) for l in list(f)[1:]]
        print('median GPU',np.median(vals_gpu))
        for tag,r in [('initial',next(r['val'] for r in logs if r['event']=='initial_test')),('final',fin.get('holdout')),('extra',fin.get('holdout_stress'))]:
            if r:print(tag,r['ge10'],r['stable'],r['by_e'])
    results=[]
    for sub in ('replays','stress'):
        for f in sorted(Path(sub).glob('*/summary.json')):
            data=read(f)
            for k,m in data.items():
                z=np.load(f.parent/(k+'.npz'))
                assert int(sum(z['count']>=10))==m['ge10'] and int(sum(z['band']>=5))==m['stable']
                assert m['moved_before_hit']==0 and m['early']==0
                vel=np.nanmedian(z['contacts'][:,1:6,1]); p=z['peaks'][:,-1]
                results.append([sub,f.parent.name,k,m['n'],m['ge10'],m['stable'],round(float(vel),4),round(float(np.nanmedian(p)*100),2) if np.isfinite(p).any() else ''])
            print(f.parent,' '.join(k+'='+str(r['ge10'])+'/'+str(r['stable']) for k,r in data.items()))
    with open('evaluation.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['set','policy','scenario','n','ge10','stable','speed_m_s','h10_cm']);w.writerows(results)
