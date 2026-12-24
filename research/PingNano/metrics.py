from pathlib import Path
import json,csv,hashlib,collections
import numpy as np,cv2 as cv
from experiment import lens
from forecast_flight import packet
ZERO=np.array([.1,-1.03,.16])
def save(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def score():
    meta={r['key']:r for p in Path().glob('meta?.jsonl') for r in map(json.loads,p.read_text().splitlines())}
    with open('detections.csv') as f:det=list(csv.DictReader(f))
    timing=json.loads(Path('gpu_ms.json').read_text())
    assert hashlib.sha256(Path('best.pt').read_bytes()).hexdigest()==Path('best.sha256').read_text().split()[0]
    stats=[];arcs=[]
    for model,ms in timing.items():
        dd=[r for r in det if r['model']==model]
        assert len(dd)==1026 and len(set(r['key'] for r in dd))==len(dd)
        print(model,np.percentile(ms,[50,95,99]),'late',sum(x>16.667 for x in ms))
        for thr in (.25,.05):
            buckets=collections.defaultdict(list);rays=collections.defaultdict(list);gt={}
            for pred in dd:
                r=meta[pred['key']];j=r['j'];s=r['status'];i=r['i']
                if r['split']!='test':continue
                t=r['t']
                gt[i]=(r['end'],np.array(r['contact']))
                hit=float(pred['score'])>=thr
                p=np.array([float(pred[k]) for k in ['x1','y1','x2','y2']]);b=np.array(r['box'])
                inter=np.prod(np.maximum(0.,np.minimum(p[2:],b[2:])-np.maximum(p[:2],b[:2])))
                iou=inter/(np.prod(b[2:]-b[:2])+np.prod(p[2:]-p[:2])-inter)
                uv=.5*(p[2:]+p[:2])
                err=np.linalg.norm(uv-np.array(r['gt']).reshape(2,2).mean(0))
                buckets[j].append((s,hit,iou>=.5,err))
                # Include all detected centres regardless of true visibility or correctness.
                if not hit:continue
                T=np.array(r['T'])
                K,D=lens(j,(424,240) if j==0 else (640,480))
                xy=cv.undistortPoints((uv+[r['x'],r['y']]-.5).reshape(1,1,2),K,D).reshape(2)
                direction=T[:3,:3]@np.r_[xy,1.];direction/=np.linalg.norm(direction)
                rng=np.random.default_rng([18,i,j])
                delay=[70.,67.3,80.5][j]+rng.uniform(-15,15)+rng.uniform(-25,25,80)[int(r['key'].split('_')[1])]
                rays[i].append(np.r_[t,j,T[:3,3]-ZERO,direction,t+.001*(delay+np.median(ms))])
            for j,group in sorted(buckets.items()):
                er=[e for s,hit,good,e in group if s=='full' and hit and good]
                full=sum(s=='full' for s,*_ in group);empty=sum(s=='out' for s,*_ in group)
                hits=sum(s=='out' and hit for s,hit,*_ in group)
                bad=sum(s=='full' and hit and not good for s,hit,good,e in group)
                stats.append(dict(model=model,threshold=thr,view=['wrist','left','right'][j],full=full,ok=len(er),wrong=bad,
                   empty=empty,false_empty=hits,partial=len(group)-full-empty,px50=round(float(np.median(er)),3) if er else '',
                   px95=round(float(np.percentile(er,95)),3) if er else ''))
            for i,(end,xy) in sorted(gt.items()):
                now=np.floor((end-.150)/.008)*.008
                rr=packet(np.array(rays[i]).reshape(-1,9),now,k=0)
                delta=1000*np.linalg.norm(rr['return_xy']-xy) if rr else None
                dt=1000*abs(rr['return_time']-end) if rr else None
                arcs.append(dict(model=model,threshold=thr,i=i,xy_mm=delta,time_ms=dt,ok=int(rr is not None and delta<15 and dt<15)))
            print(thr,[(x['ok'],x['full'],x['px50']) for x in stats[-3:]],'arc',sum(x['ok'] for x in arcs[-8:]))
    save('test.csv',stats);save('arcs.csv',arcs)
if __name__=='__main__':score()
