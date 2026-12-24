"""Rebuild all summary tables with the supplied JSONL files and NumPy."""
import csv, json, hashlib
from pathlib import Path
import numpy as np

def lines(name):
    return [json.loads(x) for x in Path(name).read_text().splitlines() if x]

def lab(rows):
    seeds=sorted(r["seed"] for r in rows)
    assert len(seeds)==len(set(seeds))
    for r in rows:
        assert r['flights']==len(r['apexes'])==int(sum(np.diff(r['times'])>=.20))
        assert r['flights']<=10 and np.isfinite(r['apexes']).all()
    success=[r for r in rows if r['flights']==10]
    nstable=sum(all(.25<=h<=.35 for h in r['apexes'][5:]) for r in success)
    med=lambda i:round(100*float(np.median([r['apexes'][i] for r in rows if len(r['apexes'])>i])),2)
    return dict(n=len(rows),ge5=sum(r['flights']>=5 for r in rows),ge10=len(success),
        stable=nstable,median_cm=[med(i) for i in (0,4,9)],
        blocked=sum(r['blocked'] for r in rows),timeouts=sum(r['timeout'] for r in rows))

def save(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run():
    models=[]
    for prefix in ['cmp','repeat']:
        for kind in ['mlp','stack','tiny']:
            data=lines(prefix+'-'+kind+'.jsonl')
            start=data[0]
            assert start['n']==4096 and start['arch']==kind
            c=[x for x in data if 'checkpoint' in x]
            assert [x['checkpoint'] for x in c]==[32,64]
            assert c[-1]['best']==c[-1]['validation']['stable']*2049+c[-1]['validation']['ge10']
            final,stress=data[-2]['final'],data[-1]['stress']
            assert final['n']==stress['n']==2048 and final['seed']==stress['seed']==138465
            assert final['by_e'][0][:2]==[.75,574] and final['by_e'][0][2]==0
            models.append(dict(arch=kind,seed=start['seed'],weights=start['weights'],
               train_s=round(c[-1]['train_s'],2),ge10=final['ge10'],stable=final['stable'],
               ge10_stress=stress['ge10'],stable_stress=stress['stable'],
               missing=round(final['missing'],4),gap95_ms=final['gap95_ms']))
    save('networks',models)
    # at64 and cmp-mlp-best have the exact same weights.
    assert Path('at64.npz').read_bytes()==Path('cmp-mlp-best.npz').read_bytes()
    groups=[]
    for name in ['check','shadow','history','tiny','newseed','rgb0','rgbTiny']:
        rgb=name.startswith('rgb')
        rows=lines(name+'.jsonl') if rgb else sum([lines(name+str(i)+'.jsonl') for i in range(4)],[])
        for label in sorted(set(r['label'] for r in rows)):
            for k in ['stock','random']:
                g=[v for v in rows if v['kind']==k and v['label']==label]
                assert sorted(x['seed'] for x in g)==list(range(200001,200001+(8 if rgb else 32)))
                for v in g:
                    rng=np.random.default_rng([v['seed'],9821])
                    d,mu=rng.uniform(25.,65.),rng.uniform(.20,.55)
                    assert np.isclose(v['damping'],d if k=='random' else 25)
                    assert np.isclose(v['mu'],mu if k=='random' else .45)
                groups.append(dict(source='rgb' if rgb else 'proxy',label=label,kind=k,**lab(g)))
    save('lab_results',groups)
    sweep=np.load('ranges.npz')
    assert np.array_equal(sweep['control'],sweep['nominal'])
    assert np.array_equal(sweep['mu_0.20'],sweep['mu_0.55'])
    save('sweep',[dict(mode=k,n=len(x),ge10=int(sum(x[:,0]>=10)),stable=int(sum(x[:,1]>=5))) for k,x in sweep.items()])
    print('networks',len(models),'lab groups',len(groups),'conditions',len(sweep.files))
if __name__=='__main__':run()
