"""Independent scoring of saved Sorbonne Lab trials, including height misses."""
from pathlib import Path
import csv,numpy as np
def stats(tag,files):
    n20=ns=0;allh=[];over=[];reach=[];target=[];gaps=[];peakZ=[];V=[];periods=[];accepted=[];stops=[];peakA=[];miss=[];eta=[];blind=[];samples=[];counts=[];full=[]
    for f in files:
        j=int(f.stem);D=np.load(f);a=D['a'];ev=D['events'];tm=ev[:,0];h=D['h']*100
        assert len(h)==len(tm)-1
        if tag!='lag80':assert not np.any(a[:,28]) and np.all(a[1:,29])
        assert np.isfinite(a).all()
        test=np.array([(a[(a[:,0]>=s)&(a[:,0]<u),3].max()-.02-a[round(s/.008),9])*100 for s,u in zip(tm,tm[1:])])
        assert np.allclose(test,h)
        ok=int(len(tm)==20);n20+=ok
        last=int(ok and min(h[-5:])>=25 and max(h[-5:])<=35)
        samples.append([tag,j,len(tm),D['stop'].item(),last,h.max(),np.median(h[-5:]) if ok else None,D['accepted'].item(),D['seen'].item(),D['offset'].max()*1000,np.ptp(a[:,9])*1000,*h])
        ns+=last;counts.append(len(tm));stops.append(D['stop'].item())
        if ok:allh.extend(h[-5:]);periods.extend(np.diff(tm)[-5:]);V.extend(D['speed'][-6:-1]*100)
        if np.any(h>=25):reach.append(np.argmax(h>=25)+1)
        peakZ.append(np.ptp(a[:,9])*1000);peakA.append(abs(np.diff(a[:,19:25],axis=0)).max()/.008)
        over.extend(h);accepted.append([D['accepted'].item(),D['seen'].item()])
        targets=D['obs'][:,0]
        gaps.append(np.max(np.diff(targets))*1000)
        for s,u,H in zip(tm,tm[1:],h):
            pred=D['pred'];pred=pred[(pred[:,0]>s)&(pred[:,0]<u)]
            if H>=25:
                packets=targets[(targets>=s)&(targets<u)]
                blind.append(np.max(np.diff(np.r_[s,packets,u]))*1000)
                full.append(len(pred)>0)
                if len(pred):
                    miss.append((pred[0,3]-u)*1000)
                    eta.append((u-pred[0,0])*1000)
    print(tag,'n',len(files),'20 hits',n20,'last 5 all 25-35',ns,'peak cm',round(max(over),2),'last 5 cm p5/50/95',np.round(np.percentile(allh,[5,50,95]),2) if allh else None,'reach median hit',np.median(reach) if reach else None)
    print('period ms',round(np.median(periods)*1000) if periods else None,'max arm acceleration rad/s2',round(max(peakA),4),'stroke p50 mm',round(np.median(peakZ),1),'strike speed p50 cm/s',round(np.median(V),2) if V else None,'accepted/received',np.sum(accepted,0),'largest gap ms',round(max(gaps),2))
    if miss:print('high bounces',len(full),'predicted',sum(full),'median p95 prediction error ms',np.abs(np.percentile(np.abs(miss),[50,95])).round(2),'median time left ms',round(np.median(eta),2),'median high gap ms',round(np.median(blind),2))
    return samples
if __name__=='__main__':
    rows=[]
    for tag in ['test30','damp45','lift25','lift45','lag80']:
        if Path(tag).exists():
            files=sorted(Path(tag).glob('*.npz'));assert len(files)==24
            rows.extend(stats(tag,files))
    with open('summary.csv','w') as f:
        w=csv.writer(f);w.writerow('test id hits reason target peak_cm last5_median_cm accepted exposures max_offset_mm stroke_mm'.split()+['height_%02d_cm'%k for k in range(1,20)])
        w.writerows([r+[None]*(30-len(r)) for r in rows])
    data=list(csv.DictReader(open('stress.csv')))
    for n,v in [(0,1),(10,1),(0,2)]:
        hits=[int(r['hits']) for r in data if int(r['delay_ticks'])==n and int(r['speed_scale'])==v]
        assert len(hits)==24
        print('old delay ms',n*8,'lateral x',v,'10 hits',hits.count(10),'median',np.median(hits))
