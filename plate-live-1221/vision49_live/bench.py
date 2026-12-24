exec(open('analysis/contact_fit.py').read().split('rows=[]')[0])
from plate_ballistic import fit,arrays
lags=np.array(json.load(open('plate_lag_v2.json'))['lag_seconds'])
from collections import defaultdict
results=defaultdict(list)
for d in sorted(Path('logs').glob('real-17979473*')):
 read(d);get()
 hits=np.array([p[np.argmin(abs(p[:,0]-(fc[fc[:,1]==i][0,0]-.10))),0] for i in np.unique(fc[:,1])])
 obs=rays()
 ats=[impact(ti)[0] for ti in hits]
 for i,at in enumerate(ats[1:]):
  ti=hits[i+1];v=impact(ti);x,R=pose(qt(at));pt=x+R@np.r_[v[6:8],.02]
  for lead in [.15,.10,.20]:
   early=fc[(fc[:,0]<at-lead)&(fc[:,1]==i+1)]
   if len(early)==0:continue
   pr=early[-1]
   results[lead,'live'].append((pr[4:6]+pr[6:8]*(at-pr[3])+O[:2]-pt[:2])*1000)
   for label,js in [('all',[0,1,2]),('sides',[1,2]),('wl',[0,1]),('wr',[0,2])]:
    rr=[row for row in obs if row[1] in js and ats[i]+.014<row[0]<=pr[2]+.00001]
    if len(rr)<5 or len(set(r[1] for r in rr))<2:continue
    z,_=fit(arrays(rr),np.zeros(3),True)
    results[lead,label].append((z[:2]+z[3:5]*(at-rr[0][0])-pt[:2])*1000)
for k,z in results.items():
 a=np.array(z);print(k,len(z),np.percentile(np.linalg.norm(a,axis=1),[50,90]).round(1),a.mean(0).round(1),a[:,0].round().astype(int) if k[0]==.15 else '')
