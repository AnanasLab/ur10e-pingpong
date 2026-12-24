"""Paired short diagnostic replays only, excluded from the main 100 runs."""
import torch as t
import numpy as np
import json,train,stroke,inspect_impact
K=1280
IDS=[13,23,46,85]
SEED=914206
@t.no_grad()
def main():
    stroke.configure(6,True);train.ARCH='tiny'
    t.backends.cuda.matmul.allow_tf32=False
    train.Fast=inspect_impact.Fast
    model=train.net().eval()
    with np.load('best.npz') as z:
        model.load_state_dict({k:t.tensor(z[k],device='cuda') for k in z.files})
    b=train.Batch(100,seed=SEED)
    # Reset by restoring every initial tensor in the captured simulation.
    # Creating an independent batch for each experiment keeps the GPU random streams matched.
    result=[]
    for i,scenario in enumerate(['baseline','e_floor_082','half_vxy','e_floor_and_half_vxy','zero_xy','zero_spin']):
        if i:b=train.Batch(100,seed=SEED)
        env=b.env
        if scenario in ('e_floor_082','e_floor_and_half_vxy'):env.params[:,0].clamp_(min=.82)
        if scenario in ('half_vxy','e_floor_and_half_vxy'):env.body[:,3:5].mul_(.5)
        if scenario=='zero_xy':env.body[:,:2].zero_()
        if scenario=='zero_spin':env.body[:,6:].zero_()
        log=t.empty((K,*b.env.trace.shape),device='cuda')
        for h in range(K):
            b.step(model(b.obs)[:,:6])
            log[h].copy_(b.env.trace)
        allruns=log.cpu().numpy().reshape(K*2,100,-1)
        for n in IDS:
            data=allruns[:,n-1]
            below=np.flatnonzero(data[:,0]<-.065)
            if len(below):data=data[:below[0]+1]
            contacts=data[data[:,3]>0]
            misses=data[data[:,8]>0]
            nvalid=int(contacts[:,4].sum())
            info=dict(scenario=scenario,id=n,n=nvalid,status='fall' if len(below) else 'ongoing',
                end_s=len(data)*.008,first_mm=float(contacts[0,7]*1000) if len(contacts) else None,
                miss_mm=(misses[:,7]*1000).tolist(),time_contact=contacts[:,5].tolist())
            result.append(info)
            print(n,scenario,nvalid,info['status'],round(info['end_s'],3),round(info['first_mm'] or 0,2),info['miss_mm'],flush=True)
            if not i:
                np.savetxt('impact-%02d.csv'%n,np.c_[np.arange(1,len(data)+1)*.008,data],delimiter=',',
                   header='t_s,ball_z,pad_radius,pad_z,contact,flight,t_cross,peak,impact_radius,miss,dist_before,dist_if_no_hit,dist_after,radius_after,vz,pad_x,pad_y,pad_z_check',comments='',fmt='%.9g')
    with open('counter.json','w') as f:json.dump(result,f,indent=2)
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()):main()
