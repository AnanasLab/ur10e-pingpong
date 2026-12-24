"""Rebuild comparison tables from the saved experiment outputs."""
import numpy as np, json, csv,glob
def write(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def summarise():
    records=[json.loads(x) for fn in sorted(glob.glob('pairs?.jsonl')) for x in open(fn)]
    retest=[json.loads(x) for fn in sorted(glob.glob('retest?.jsonl') + glob.glob('half?.jsonl')) for x in open(fn)]
    assert len(records)==144 and len(retest)==144
    for v in retest:v['label']='new_'+v['label']
    records.extend(retest)
    out=[]
    for kind in ['random','d65']:
        for label in ['orig','servo','wide','new_orig','new_half','new_wide']:
            g=sorted([v for v in records if v['label']==label and v['kind']==kind],key=lambda v:v['seed'])
            assert [r['seed'] for r in g]==list(range(200001,200025))
            for v in g:
                assert len(v['apexes'])==v['flights']==sum(np.diff(v['times'])>=.2)
            assert all(np.all(np.diff(v['times'])>=.2) for v in g)
            match=np.array([[v[x] for x in ('z','damping','mu')] for v in g])
            if label=='orig':ref=match
            else:assert np.array_equal(ref,match)
            ok=np.array([v['flights']==10 and all(.25<=h<=.35 for h in v['apexes'][-5:]) for v in g])
            if label=='orig': init=ok
            peaks=[v['apexes'][9] for v in g if v['flights']==10]
            out.append(dict(kind=kind,mode=label,n=len(g),ge5=sum(v['flights']>=5 for v in g),ten=len(peaks),
                stable=sum(ok),wins=sum(ok&~init),losses=sum(~ok&init),median10cm=round(100*np.median(peaks),2) if peaks else '',
                blocks=sum(v['blocked'] for v in g),timeout=sum(v['timeout'] for v in g)))
    write('native',out)
    for row in out:print(*row.values())
    if not glob.glob('transfer.npz'):return
    d=np.load('transfer.npz')
    out=[]
    for name,a in d.items():
        assert a.shape==(1024,3) and np.all(a[:,1]<=5)
        ok=a[:,1]==5
        ref=d['cmp-tiny-best_orig_'+name.split('_')[-1]][:,1]==5
        out.append(dict(name=name,n=len(a),ten=sum(a[:,0]>=10),stable=sum(ok),wins=sum(ok&~ref),losses=sum(~ok&ref),
            median10cm=round(float(np.median(a[a[:,0]>=10,2]))*100,1)))
    write('tensor',out)
    for row in out:print(*row.values())
if __name__=='__main__':summarise()
