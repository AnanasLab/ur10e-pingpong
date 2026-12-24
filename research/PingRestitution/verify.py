"""Check delivered files, identity of both parent networks and paired initial conditions."""
import numpy as np,json
from pathlib import Path
from summary import policy,digest
for folder in (Path('.'), Path('raised')):
    for line in (folder/'remote/sha256.txt').read_text().splitlines():
        sha,name=line.strip().split()
        assert digest(folder/name)==sha,name
    assert np.array_equal(policy(folder/'initial.npz'),policy(folder/'remote/run/snapshots/u0000000.npz'))
    assert np.array_equal(policy(folder/'remote/run/best.npz'),policy(folder/'remote/run/snapshots'/('u%07d.npz'%json.loads((folder/'remote/run/status.json').read_text())['best_update'])))
assert np.array_equal(policy('remote/run/best.npz'),policy('raised/initial.npz'))
for group in ['replays','stress']:
    for f in Path(group,'before').glob('*.npz'):
        ref=np.load(f)
        for z in f.parent.parent.glob('*/'+f.name):
            a=np.load(z)
            for k in ('ids','height','vxy','release','lag','central','edge'):
                assert np.array_equal(ref[k],a[k]),(f,z,k)
            assert np.nanmin(a['moved']-a['first'])>0
            c=a['contacts']
            assert np.nanmax(np.abs(c[:,:,2]-c[:,:,1]+c[:,:,4]*(c[:,:,0]-c[:,:,1])))<1.e-4
            assert np.isfinite(a['peaks']).sum()==a['count'].sum()
for trace,label in [('before','before'),('tuned','tuned'),('raised','raised-mid_joint')]:
    with np.load('profiles/'+trace+'.npz') as a,np.load('replays/'+label+'/fixed-729.npz') as b:
        for k in ['band','count','peaks','contacts']:
            assert np.array_equal(a[k],b[k],equal_nan=True),(trace,k)
for group in ['initial','isolation','final']:
    folder=Path('limits')/group
    for tag,d in json.loads((folder/'stats.json').read_text()).items():
        for scenario in (['matched','fixed-729'] if group=='final' else ['fixed-729']):
            base=np.load('replays/raised-mid_joint/'+scenario+'.npz')
            with np.load(folder/(tag+('_'+scenario if group=='final' else '')+'.npz')) as a:
                for k in ('ids','height','vxy','release','lag','central','edge'):
                    assert np.array_equal(base[k],a[k]),(group,tag,scenario,k)
                stable=(np.abs(a['peaks'][:,5:]-.30)<=.05).all(1)
                assert np.array_equal(stable,a['band']==5)
                r=d[scenario] if group=='final' else d
                assert int(stable.sum())==r['stable'] and int((a['count']>=10).sum())==r['ge10']
                if tag=='high78':
                    for k in ('contacts','peaks','count','band'):
                        assert np.array_equal(a[k],base[k],equal_nan=True)
print('Source hashes, policy provenance, paired starts, impact law, profiles and limit comparisons verified.')
