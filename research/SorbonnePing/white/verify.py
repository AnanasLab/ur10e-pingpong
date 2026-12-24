"""Validate saved episodes and metrics. Requires only numpy for archive inspection."""
import numpy as np,struct,json,csv
from pathlib import Path
def check():
    for k in ['white-40','racket']:
        b=Path('models/'+k+'.glb').read_bytes()
        magic,version,size,m=struct.unpack_from('<4sIII',b)
        d=json.loads(b[20:20+m])
        assert magic==b'glTF' and version==2 and size==len(b)
        dims=[d['accessors'][x['primitives'][0]['attributes']['POSITION']] for x in d['meshes']]
        extents=np.max([x['max'] for x in dims],0)-np.min([x['min'] for x in dims],0)
        print(k,'size mm',np.round(extents*1000,3),'parts',len(dims))
        assert np.allclose(extents,[.04]*3 if k=='white-40' else [.152,.264,.0234],atol=.0001)
    q=np.load('flights.npz')
    assert len(q['ev'])==1536 and np.isfinite(q['ev']).all()
    raw=np.load('raw_rgb.npz')
    assert np.array_equal(raw['idx'][48:],np.arange(1152,1536))
    assert np.all(raw['raw'][:,:,1]-raw['raw'][:,:,0]==9)
    print('raw frames',raw['raw'][48:].shape,'valid centres',np.isfinite(raw['raw'][48:,:,[2,6]]).sum((0,1)))
    with np.load('rgb_predictions.npz') as stored:
        for r in csv.DictReader(open('rgb_score.csv')):
            a=stored[r['mode']+'_'+r['n']]
            p=a[:,3:6] if r['method']=='mlp' else a[:,6:9]
            delta=p-a[:,:3]
            errors=np.linalg.norm(delta[:,:2],axis=1)
            assert np.isfinite(errors).sum()==int(r['valid'])
            assert np.allclose(np.nanpercentile(errors,[50,95]),[float(r[k]) for k in ['xy50_mm','xy95_mm']],atol=.0001)
            assert np.allclose(np.nanpercentile(abs(delta[:,2]),[50,95]),[float(r[k]) for k in ['t50_ms','t95_ms']],atol=.0001)
    rows=list(csv.DictReader(open('closed.csv')))
    assert len(rows)==192
    totals=[]
    for pose in ['high','low']:
        for m in ['level','physics','hybrid','track']:
            trials=[r for r in rows if r['pose']==pose and r['method']==m]
            assert [int(r['id']) for r in trials]==list(range(24))
            scores=[];misses=[];gaps=[];detection=[];drops=[];offsets=[]
            for r in trials:
                j=int(r['id']);tag=pose+'-'+m+'-'+str(j)
                a=np.load('record/'+tag+'.npz')
                ev=a['events'];fore=a['forecast'];state=a['a']
                assert np.isfinite(state).all() and np.isfinite(fore).all()
                assert np.allclose(state[0,1:4],q['a'][1152+j,0,1:4])
                assert len(ev)==int(r['hits']) and (len(ev)==10)==(r['reason']=='goal')
                assert np.all(ev[1:,7]>=.03)
                assert not np.any(state[:,28]) and np.all(state[1:,29]==1)
                scores.append(len(ev));drops.append(np.max(np.linalg.norm(state[:,25:28],axis=1))*1e3)
                if m!='level':
                    detection.append((int(r['detected']),int(r['exposures'])))
                if m in ('physics','hybrid'):
                    for v in fore:
                        ix=np.searchsorted(ev[:,0],v[0])
                        if ix>=len(ev) or v[0]<ev[0,0]:continue
                        misses.append([np.linalg.norm(ev[ix,1:3]-v[2:4])*1e3,abs(ev[ix,0]-v[4])*1e3])
                        gaps.append((ev[ix,0]-v[0])*1e3)
                for point in ev:
                    near=int(np.rint(point[0]*125))
                    offsets.append(np.linalg.norm(point[1:3]-state[near,7:9])*1000)
            det=np.sum(detection,axis=0) if detection else [0,0]
            ms=[*np.percentile(misses,[50,95],axis=0).T.ravel(),np.median(gaps)] if misses else [None]*5
            result=[pose,m,scores.count(10),len(scores),np.mean(scores),*det,max(drops),np.median(offsets),np.percentile(offsets,95),len(misses),*ms]
            totals.append([round(float(v),3) if isinstance(v,(float,np.floating)) else v for v in result])
            print(*totals[-1])
    with open('summary.csv','w') as out:
        w=csv.writer(out)
        w.writerow('pose method success trials mean_hits detected exposures max_slip_mm distance50_mm distance95_mm forecasts xy50_mm xy95_mm t50_ms t95_ms remaining50_ms'.split())
        w.writerows(totals)
if __name__=='__main__':check()
