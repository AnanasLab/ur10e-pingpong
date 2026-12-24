"""Inspect exactly the pretrain contact rule, with a passive callback in fast.py."""
import numpy as np, torch as t, json
from fast import Fast,dot,norm
def run(n=4096,steps=110):
    t.set_num_threads(1)
    t.manual_seed(89162)
    with np.load('kin-projection-48.npz') as a:
        model={k:t.Tensor(a[k]) for k in a}
    env=Fast(n,device='cpu',kin=True)
    initial=env.body[:,:9].numpy().copy(); params=env.params.numpy().copy()
    live=t.ones(n,1,dtype=t.bool)
    idx=t.arange(n)[:,None]
    records=[]
    def trace(contact,rho,imp,slip,normal,out,local,e,pr,normal_vec,approach,j):
        select=(live&contact)[:,0]
        if not select.any():return
        # Two counterfactual impulses at the same incoming state.
        def outgoing(mu,c):
            impulse=(-(1+c)*normal).clamp(min=0)
            ratio=mu*impulse/norm(slip)
            jt=-slip*t.clamp(ratio,max=.4)
            return approach+normal_vec*impulse+jt
        ref=outgoing(pr[:,2:3],e)
        assert (ref-out)[select].abs().max()<1.e-5
        delta_mu=(outgoing(.20,e)-outgoing(.42,e)).norm(dim=1,keepdim=True)
        mult=e/pr[:,0:1]
        delta_e=(outgoing(pr[:,2:3],.90*mult)-outgoing(pr[:,2:3],.75*mult)).norm(dim=1,keepdim=True)
        cap=.4*norm(slip)/imp.clamp(min=1.e-6)
        col=[idx,j,rho,normal,e,cap,delta_mu,delta_e,approach[:,2:3],local[:,2:3],out[:,2:3],dot(normal_vec,local)]
        records.append(t.cat(col,dim=1)[select].numpy())
    env.trace=trace
    with t.no_grad():
        for i in range(steps):
            x=env.obs
            for j in (0,2,4):
                y=t.nn.functional.linear(x,model[f'{j}.weight'],model[f'{j}.bias'])
                x=t.tanh(y)
            _,_,done,*_=env.step(y[:,:5])
            live.logical_and_(~done.bool())
    r=np.concatenate(records)
    ids,first=np.unique(r[:,0],return_index=True)
    def stat(a):
        q=lambda x:np.round(np.percentile(x,[5,50,95]),6).tolist()
        return dict(n=len(a),rho_mm=q(a[:,2]*1000),effective_e=q(a[:,4]),rim=int((a[:,2]>.054).sum()),
            mu_required=q(a[:,5]),mu_affected=int((a[:,6]>1e-6).sum()),delta_e_speed=q(a[:,7]),
            incoming_vz=q(a[:,8]),paddle_vz=q(a[:,9]),outgoing_vz=q(a[:,10]),paddle_vn=q(a[:,11]),
            reaches_30cm_even_without_drag=int((a[:,10]>=np.sqrt(19.62*.30)).sum()))
    summary=dict(n=n,steps=steps,live_at_end=int(live.sum()),first=stat(r[first]),all=stat(r))
    print(summary)
    np.savez_compressed("impulses.npz",initial=initial,params=params,contacts=r,first=first)
    json.dump(summary,open('impulses.json','w'),indent=2)
if __name__=='__main__':run()
