"""Close a fixed-size batch at the first requested contact count or fall per lane.
The original run was already live when the 10,000 cutoff was added.
Only stop the exact container for this run after writing the complete snapshot.
"""
from pathlib import Path
import sys, time, json, gzip, os, subprocess, hashlib
N = 100
LIMIT = 10000

def extract(path):
    with gzip.open(path,'rt') as f:
        source=json.load(f)
    rows=source['runs']
    assert len(rows)==N and [r['id'] for r in rows]==list(range(1,N+1))
    clean=[]
    for r in rows:
        ct=r['contact']
        stop=None
        n=0
        for i,c in enumerate(ct):
            n+=int(c[1])
            if n==LIMIT:
                stop=i+1
                break
        if stop is None and r['fall_s'] is None:
            return None
        if stop is None:
            assert r['prev_z']>=-.065>r['fall_z']
            end=r['fall_s']
        else:
            end=ct[stop-1][0]
            if r['fall_s'] is not None: assert end<=r['fall_s']
        clean.append(dict(id=r['id'],body=r['body'],params=r['params'],acc=r['acc'],
            contact=ct[:stop],miss=[x for x in r['miss'] if x<=end],status='limit' if stop else 'fall',
            end_s=end,n=n,fall_z=None if stop else r['fall_z'],prev_z=None if stop else r['prev_z']))
    return dict(n=N,seed=914206,limit=LIMIT,snapshot_s=source.get('t'),runs=clean)

def save(report):
    with gzip.open('runs.tmp','wt',compresslevel=2) as f:json.dump(report,f,separators=(',',':'),allow_nan=False)
    os.replace('runs.tmp','runs.json.gz')
    print('saved',len(report['runs']),sum(r['status']=='limit' for r in report['runs']),
          hashlib.sha256(Path('runs.json.gz').read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    if len(sys.argv)==2:
        result=extract(sys.argv[1])
        assert result is not None
        save(result)
    elif len(sys.argv)==3 and sys.argv[1]=='--watch':
        cid=sys.argv[2]
        def check():
            q=json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
            assert q['Id']==cid and q['Args']==['-u','fall.py'] and q['Path']=='python'
            assert [m['Source'] for m in q['Mounts'] if m['Destination']=='/work']==[str(Path.cwd())]
            assert q['State']['Running']
        check()
        last=None
        while True:
            if Path('falls.json.gz').exists():
                save(extract('falls.json.gz'))
                break
            p=json.loads(Path('progress.json').read_text())
            remaining=[r['v'] for r in p['runs'] if r['fall_s'] is None and r['v']<LIMIT]
            if p['t']!=last:
                print('time',p['t'],'remaining',len(remaining),'minimum',min(remaining,default=LIMIT),flush=True)
                last=p['t']
            if not remaining:
                path=Path('snapshot.json.gz')
                version=path.stat().st_mtime_ns
                if version!=globals().get('checked'):
                    checked=version
                    result=extract(path)
                    if result is not None:
                        save(result)
                        check()
                        subprocess.run(['docker','stop','--time','5',cid],check=True)
                        break
            time.sleep(4)
    else:
        raise SystemExit('Usage: python limit.py snapshot.json.gz')
