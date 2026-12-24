"""One variable at a time, identical start draws and camera/command randomness.
Exercise the same trained tiny policy. These extremes are diagnostics, not distributions.
"""
import torch as t, numpy as np, json
import train

@t.no_grad()
def test():
    t.backends.cuda.matmul.allow_tf32=False
    train.ARCH="tiny"
    policy=train.net()
    policy.load_state_dict({k:t.tensor(v,device="cuda") for k,v in np.load('cmp-tiny-best.npz').items()})
    n=1024
    def evaluate(mode):
        b=train.Batch(n,seed=50505)
        s=b.env
        pr=s.params
        def radius(x,a):
            x.mul_(a/x.norm(dim=1,keepdim=True).clamp(min=1e-7))
        kind,_,level=mode.partition('_')
        if level:
            w=float(level)
            if kind=='xy':radius(s.body[:,:2],w)
            elif kind=='v':radius(s.body[:,3:5],w)
            elif kind=='spin':radius(s.body[:,6:8],w)
            elif kind=='z':s.body[:,2]=w
            elif kind=='cam':pr[:,6:9]+=w
            elif kind=='elastic':pr[:,0]=w
            elif kind=='drag':pr[:,1]=w
            elif kind=='mu':pr[:,2]=w
            elif kind=='stick':pr[:,4]=w
            elif kind=='cmd':pr[:,5]=w
            else:raise ValueError(kind)
        x=b.obs
        active=t.ones(n,1,device='cuda')
        hits=active*0
        band=hits.clone()
        for i in range(625):
            x,_,d,f,z,_=b.step(policy(x)[:,:6])
            hits+=active*f
            band+=active*f*(hits>5)*(abs(z-.30)<=.05)
            active*=((1-d)*(hits<10))
        return t.cat((hits,band),1).cpu().numpy()
    results={}
    for setting in ['nominal','elastic_0.80','elastic_0.90','elastic_0.96',
                    'v_0','v_0.135','z_0.30','z_0.50','xy_0','xy_0.024',
                    'spin_0','spin_5','drag_0','drag_0.16','mu_0.20','mu_0.55',
                    'stick_-0.25','stick_0.20','cmd_0.054','cmd_0.086','cam_0.02','control']:
        v=evaluate(setting)
        results[setting]=v
        print(setting,int(sum(v[:,0]>=10)),int(sum(v[:,1]>=5)),flush=True)
    assert np.array_equal(results['nominal'],results['control'])
    np.savez_compressed("ranges.npz",**results)
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()):test()
