"""Offline timing errors. Logs never enter the controller. Stop per episode as in check_control."""
from pathlib import Path
import numpy as np, torch, json, csv
import check_control as cc
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    f=Path('eval')
    a=dict(np.load(f/'all.npz'));choose=a['part']=='test'
    ids,guess=a['ids'][choose],a['selected'][choose]
    D=dict(np.load(f/'matched.npz'))
    model=cc.build('cpu')
    def audit(self,plan,now,hit,start,done):
        log.append(torch.cat((plan,now,hit,start,done,self.tick+1==torch.ceil(plan/.016)),1).cpu().numpy().copy())
    log=[]
    cc.fast.Fast.log_contact=audit
    cc.fast.Fast.use_planned_reset=True
    result=cc.run(np.arange(len(ids)),guess,model,'cpu',D)
    assert result['counts']==json.loads((f/'planned.json').read_text())['planned']['counts']
    events=np.stack(log,1);rows=[];hits=0;resets=0
    for i,seq in zip(ids,events):
        end=np.flatnonzero((seq[:,4]>0)|(seq[:,2].cumsum()>=11))
        if len(end):seq=seq[:end[0]+1]
        h=seq[seq[:,2]>0,3]
        rr=seq[seq[:,5]>0,:2]
        hits+=len(h);resets+=len(rr)
        for p,at in rr:
            if not len(h):continue
            ix=np.argmin(abs(h-at))
            if abs(h[ix]-at)>.100:continue
            rows.append([i,ix+1,h[ix],p,at,1000*(p-h[ix]),1000*(at-h[ix])])
    assert len(set((i,j) for i,j,*_ in rows))==len(rows)
    z=np.array(rows)
    with open(f/'timing.csv','w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['episode','hit','true_s','prediction_s','reset_s','prediction_error_ms','reset_error_ms'])
        w.writerows(rows)
    summary=dict(hits=hits,resets=resets,matched=len(rows))
    for k,v in [('prediction',z[:,-2]),('reset',z[:,-1])]:
        summary[k]=dict(median_signed_ms=float(np.median(v)),absolute_ms_p50_p90_p95=np.quantile(abs(v),[.5,.9,.95]).tolist())
    print(summary)
    (f/'timing.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
