from pathlib import Path
import numpy as np,json,sys
D=Path(sys.argv[1])
a=[json.loads(line) for line in (D/sys.argv[2]).read_text().splitlines()]
report={}
for m in dict.fromkeys(r['profile'] for r in a):
 rows=[r for r in a if r['profile']==m]
 print(m,len(rows),'held',sum(r['held'] for r in rows),'blocked',sum(r['blocked']>0 for r in rows),'early',sum(r['early'] for r in rows),'sat',sum(r['sat'] for r in rows))
 if m=='stock' and (D/'stock_previous.jsonl').is_file():
    old={r['seed']:r for r in map(json.loads,(D/'stock_previous.jsonl').read_text().splitlines())}
    print('old speed reproduced',max(abs(r['details'][0][0]-old[r['seed']]['details'][0][0]) for r in rows if r['details']))
 def quant(x):
    return [round(float(f),5) for f in np.percentile(x,[10,50,90])] if len(x) else []
 results=[]
 for j in (0,1):
    pairs=[(r,r['details'][j]) for r in rows if len(r['details'])>j]
    data=np.array([p for r,p in pairs])
    if not len(data):continue
    heights=[r['heights'][j] for r in rows if len(r['heights'])>j]
    s=dict(n=len(data),speed=quant(data[:,0]),need=quant(data[:,1]),fast=int((data[:,0]>=data[:,1]).sum()),height=quant(heights),band=sum(.25<=z<=.35 for z in heights))
    print(j+1,s)
    traces=[]
    for r,p in pairs:
        t=np.array(r['trace'])
        traces.append(t[(t[:,0]>=p[5]-.16)&(t[:,0]<=p[5]+1e-8)])
    both=np.vstack(traces)
    accmax=np.abs(both[:,9:15]).max(0)
    cap=both[both[:,7]>1+1e-6]
    counts=np.bincount(cap[:,8].astype(int),minlength=7)[1:]
    s['peak_acc']=np.round(accmax,3).tolist()
    s['fraction_clamped']=round(len(cap)/len(both),3)
    s['by_axis']=counts.tolist()
    s['med_peak_request_reference_plate']=np.round(np.median([t[:,[2,3,1]].max(0) for t in traces],0),4).tolist()
    s['med_at_request_reference_plate']=np.round(np.median([t[-1,[2,3,1]] for t in traces],0),4).tolist()
    if not j:print('acc',s['peak_acc'],'limited',s['fraction_clamped'],counts,'median peaks',s['med_peak_request_reference_plate'],'at hit',s['med_at_request_reference_plate'])
    results.append(s)
 report[m]=results
if 'stock' in report and 'j69' in report:
    masks={m:{r['seed']:r['details'][0][0] for r in a if r['profile']==m and r['details']} for m in ['stock','j69']}
    delta=np.array([v-masks['stock'][k] for k,v in masks['j69'].items() if k in masks['stock']])
    print('delta',len(delta),quant(delta),int((delta>0).sum()))
(D/'report.json').write_text(json.dumps(report,indent=2))

