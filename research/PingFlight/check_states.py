"""Verify timing, paired samples and offline scores. No camera or robot control."""
from score import *
def write_probes():
    rows=[]
    for fname in ['modes','repeat','steady']:
        r=list(map(json.loads,Path(fname+'.jsonl').read_text().splitlines()))
        for rec in r:
            if 'run' not in rec:continue
            j=SER.index(rec['sn'])
            rows.append({'trial':rec['run'],'camera':['D405','D455 left','D455 right'][j],'profile':'x'.join(map(str,rec.get('mode',[]))),
             'observed_fps':rec.get('fps',''),'frames':rec.get('n',0),'skipped':rec.get('drops',''),'p95_ms':rec.get('period',['']*3)[2],
             'exposure_us':rec.get('exposure_us','') if rec.get('exposure_us',-1)>0 else '', 'status':rec.get('error','OK')})
    assert len(rows)==27
    assert all(r['skipped']==0 and r['frames']>2000 for r in rows if r['trial']=='steady')
    save('hardware.csv',rows)
def test_one(r,i):
    rays=get_rays(r,i,'fast')
    a=r['a']
    now=np.floor((a[-1,0]-.15)/.008)*.008
    x=packet(rays,now)
    # Adding or replacing future detections must never affect any output.
    v=rays.copy()
    v[rays[:,-1]>now,:8]=np.nan
    y=packet(v,now)
    assert (x is None)==(y is None)
    if x:
        for key in x:np.testing.assert_array_equal(x[key],y[key])
        assert x['age']>=0 and x['return_time']>now and sum(x['counts']>0)>=2
def audit(folders,start=0,n=24):
    write_probes()
    for i in range(start,start+n):
        for m,(kind,h) in enumerate(CASES):
            prv=None
            for folder in folders:
                with np.load(f'{folder}/{i}-{m}.npz') as f:d=dict(f)
                a,arm,e,k=flight(i,kind,h)
                np.testing.assert_allclose(d['a'],a,atol=1e-11)
                assert .75<=d['e']<=.90 and np.allclose(d['arm'],arm)
                assert abs(a[-1,3]-.02)<1e-9 and a[-1,6]<0
                assert d['data'][:,1].min()>=0 and d['data'][:,1].max()<=a[-1,0]
                if prv is not None:
                    for key in ['T','a','e','k','arm']:np.testing.assert_array_equal(d[key],prv[key])
                    np.testing.assert_array_equal(d['data'][:,:6],prv['data'][:,:6])
                if kind=='arc':test_one(d,i)
                prv=d
    print(f'Verified timestamps, drop/return conditions, {n} x 7 trajectories, and isolation from future packets.')
if __name__=='__main__':
    audit(sys.argv[1:] or ['rays','contrast_rays'])
    if len(sys.argv)==1:audit(['holdout'],24,16)
