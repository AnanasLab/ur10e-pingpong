import json,statistics as st, pathlib, csv
base=pathlib.Path(__file__).resolve().parent
old=base.parents[1]/'PingLimits'
def read(*patterns):
    d={}
    for folder,p in patterns:
        for f in sorted(folder.glob(p)):
            for v in map(json.loads, f.open()):
                if v['label'] not in ('wide','half'):continue
                assert len(v['apexes'])==v['flights']==sum(b-a>=.2 for a,b in zip(v['times'],v['times'][1:]))==len(v['times'])-1
                v['ok']=v['flights']==10 and all(.25<=q<=.35 for q in v['apexes'][-5:])
                d[(v['label'],v['kind'],v['seed'])]=v
    assert len(d)==96
    return d
d0=read((old,'half?.jsonl'),(old,'retest?.jsonl'))
d1=read((base,'check?.jsonl'))
rows=[]
for a,acc in [('half',4.5),('wide',6)]:
 for kind in ['random','d65']:
    keys=[(a,kind,i) for i in range(200001,200025)]
    assert all(d0[k][f]==d1[k][f] for k in keys for f in ('z','damping','mu'))
    row={'acc':acc,'contact':kind,'n':len(keys)}
    for name,ds in [('start',d0),('best',d1)]:
        g=[ds[k] for k in keys]
        peaks=[v['apexes'][9] for v in g if v['flights']==10]
        row[name+'_ten']=len(peaks)
        row[name+'_stable']=sum(v['ok'] for v in g)
        row[name+'_cm10']=round(st.median(peaks)*100,2) if peaks else ''
        row[name+'_blocked']=sum(v['blocked'] for v in g)
    row['gained']=sum(not d0[k]['ok'] and d1[k]['ok'] for k in keys)
    row['lost']=sum(d0[k]['ok'] and not d1[k]['ok'] for k in keys)
    print(row)
    rows.append(row)
with (base/'paired.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
