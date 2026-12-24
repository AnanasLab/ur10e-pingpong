"""Offline integrity and consistency checks. Needs only numpy and the archive."""
from pathlib import Path
import numpy as np, json,csv
def many(name):
    return sum([json.load(open(name+str(i)+'.json')) for i in range(4)],[])
def counts(rows):
    n=len(rows)
    f=np.array([int(e['flights']) for e in rows])
    return dict(n=n,mean=round(float(f.mean()),4),gte1=int(sum(f>=1)),gte3=int(sum(f>=3)),gte5=int(sum(f>=5)),gte10=int(sum(f>=10)),
             blocks=sum(int(e.get('blocks',e.get('blocked',0))) for e in rows),
             timeout=sum(int(e.get('timeout',e.get('timed_out',e.get('censored',0)))) for e in rows))
def paired(a,b):
    i={v['seed']:int(v['flights']) for v in a}
    j={v['seed']:int(v['flights']) for v in b}
    assert i.keys()==j.keys()
    delta=np.array([j[k]-i[k] for k in i])
    return dict(better=int(sum(delta>0)),same=int(sum(delta==0)),worse=int(sum(delta<0)),
                new5=sum(i[k]<5<=j[k] for k in i),lost5=sum(j[k]<5<=i[k] for k in i))
def check():
    out={}
    for mode in ['capture','high','low','raised']:
        d=np.load(mode+'.npz')
        assert np.array_equal(d['seed'],np.repeat(np.arange(100001,100257),16))
        assert np.array_equal(d['frame'],np.tile(np.arange(16),256))
        assert d['yolo'].shape==(4096,3,3)
        stats=json.load(open(mode+'-forecast.json'))
        assert sum(stats['reason'].values())==256
        r=stats['modes']
        assert r['xyz2mm']['ready']==251
        out[mode+'_forecast']=r['RGB']
        if mode=='capture':continue
        b=json.load(open(mode+'.fbo.json'))
        assert [b[k] for k in ['wrist','left','right']]==([[1280,720],[1280,800],[1280,800]] if mode=='high' else [[424,240],[640,480],[640,480]])
        a=json.load(open(mode+'.json'))
        assert abs(sum(x[0] for x in a['intervals'])-a['total_sec'])<1.e-5
        out[mode+'_time']={k:round(a[k],4) for k in ['total_sec','total_no_inference_sec','inference_sec','triples_sec']}
    d1=np.load('low.npz')
    d2=np.load('high.npz')
    assert all(np.allclose(d1[k],d2[k]) for k in ['seed','t','xyz','v','T','hit'])
    f=list(csv.DictReader(open('fresh.csv')))
    assert len(f)==512
    for item in json.load(open('fresh.json')):
        g=[x for x in f if x['mode']==item['mode'] and item['lo']<=float(x['z0'])<item['hi']]
        assert len(g)==item['n']
        for k in ['ready','both15']:assert sum(int(x[k]) for x in g)==item[k]
    closed=list(map(json.loads,open('closed.jsonl')))+list(map(json.loads,open('fixed.jsonl')))
    rgb={}
    for mode in ['low','raised','ref']:
        z=sorted([e for e in closed if e['mode']==mode],key=lambda e:e['seed'])
        assert [e['seed'] for e in z]==list(range(100001,100065))
        for a in z:
            assert a['hits']==len(a['times_s']) and sum(np.diff(a['times_s'])>=.20)==a['flights']
            assert 0<=a['flights']<=5
        rgb[mode]=z
        last=[np.diff(e['times_s'])[-1] for e in z if e['flights']==5]
        out['rgb_'+mode]={**counts(z),**{k:sum(a[k] for a in z) for k in ['lead70','on_time','loss_short']},
            'last_interval_median_sec':round(float(np.median(last)),4),'first_contact':sum(a['hits']>0 for a in z)}
    assert [(a['z0'],a['cmd_nominal_ms']) for a in rgb['low']]==[(a['z0'],a['cmd_nominal_ms']) for a in rgb['ref']]
    out['paired_original_to_ref']=paired(rgb['low'],rgb['ref'])
    out['paired_original_to_raised']=paired(rgb['low'],rgb['raised'])
    for mode in ('low','ref'):
        for lo,hi in [(0,.0675),(.0675,.1),(.1,.136)]:
            v=np.linalg.norm(d1['v'][::16,:2],axis=1)
            out[f'rgb_{mode}_v{lo}']=counts([e for e in rgb[mode] if lo<=v[e['seed']-100001]<hi])
    factors=sum([list(csv.DictReader(open('factor'+str(i)+'.csv'))) for i in range(4)],[])
    for label in sorted(set(r['case'] for r in factors)):
        rows=[r for r in factors if r['case']==label]
        assert len(rows)==64
        out['factors_'+label]=counts(rows)
    for name,base,n in [('dev',130001,48),('holdout',200001,64)]:
        g=many(name);parts={}
        for variant in sorted(set(x['variant'] for x in g)):
            z=[e for e in g if e['variant']==variant]
            assert sorted(e['seed'] for e in z)==list(range(base,base+n))
            parts[variant]=z
            out[name+'_'+variant]=counts(z)
            if name=='holdout':
                assert all(sum(np.diff(e['times'])>=.2)==e['flights'] for e in z)
        if name=='holdout':
            out['net_contribution']=paired(parts['ref_zero'],parts['ref'])
            out['startup_contribution']=paired(parts['ref_stock'],parts['ref'])
            out['contact_change']=paired(parts['ref'],parts['ref_random'])
    r=many('holdout')+many('separate')
    table={(x['variant'],x['seed']):x for x in r}
    assert len(table)==8*64
    for v in ['ref_damping','ref_friction']:
        out['holdout_'+v]=counts([x for x in r if x['variant']==v])
    ht=many('heights')
    for v in ['ref','ref_random']:
        subset=[z for z in ht if z['variant']==v]
        assert len(subset)==64
        for z in subset:
            assert z['times']==table[v,z['seed']]['times']
            assert len(z['apexes'])==z['flights']
        med=[round(100*float(np.median([x['apexes'][j] for x in subset if x['flights']>j])),2) for j in range(10)]
        out['height_'+v]=dict(med_cm=med,last_five_in_band=sum(x['flights']==10 and all(.25<=u<=.35 for u in x['apexes'][5:10]) for x in subset))
    if Path('long.jsonl').exists():
        rows=list(map(json.loads,open('long.jsonl')))
        assert len(rows)==64
        test={}
        for m in ['stock','random']:
            test[m]=a=[x for x in rows if x['mode']==m]
            v='ref' if m=='stock' else 'ref_random'
            assert sorted(x['seed'] for x in a)==list(range(200001,200033))
            for x in a:
                assert sum(np.diff(x['times_s'])>=.20)==x['flights']
                assert all(np.isclose(x[k],table[v,x['seed']][k]) for k in ['damping','friction'])
            out['long_'+m]=counts(a)
            out['long_'+m]['med_intervals_ms']=[round(1000*float(np.median([np.diff(x['times_s'])[j] for x in a if x['flights']>j]))) if any(x['flights']>j for x in a) else None for j in [0,4,9]]
        out['long_paired']=paired(test['stock'],test['random'])
    out['missed_deadline_then_5']=sum(e['lead70']==0 and e['flights']==5 for e in rgb['ref'])
    d=np.load('impulses.npz')
    first=d['contacts'][d['first']]
    assert len(first)==4096 and len(np.unique(first[:,0]))==4096
    out['impact']=dict(n=len(d['contacts']),down=int(sum(first[:,9]<0)),mu=int(sum(d['contacts'][:,6]>1.e-6)),
        change_e_median=round(float(np.median(first[:,7])),4))
    assert len(list(csv.DictReader(open('drop.csv'))))==448
    return out
if __name__=='__main__':
    result=check()
    for k,v in result.items():print(k,v)
    Path('results.json').write_text(json.dumps(result,indent=2)+'\n')
