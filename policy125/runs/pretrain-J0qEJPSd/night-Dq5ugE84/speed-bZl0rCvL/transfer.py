"""Compare the identical simulated batches with changed servo or planning limits."""
import train, torch as t, numpy as np, json
import stroke as st

@t.no_grad()
def test():
    t.backends.cuda.matmul.allow_tf32=False
    train.ARCH='tiny'
    policy=train.net()
    results={}
    for source,choices in [('cmp-tiny-best',{'orig':(3,False),'servo':(6,False),'plan':(3,True),'half':(4.5,True),'wide':(6,True),'tuned':(6,True,.8)}),
                           ('more-best',{'orig':(3,False),'wide':(6,True)})]:
        policy.load_state_dict({k:t.tensor(v,device='cuda') for k,v in np.load(source+'.npz').items()})
        for name,opts in choices.items():
            st.configure(*opts)
            for e in ([.8] if name in ('plan','half','tuned') else [.8,None]):
                b=train.Batch(1024,seed=50505)
                if e is not None:b.env.params[:,0].fill_(e)
                x=b.obs
                active=t.ones(1024,1,device='cuda')
                hits=active*0;band=hits.clone();h=hits.clone()
                for i in range(625):
                    x,_,d,f,z,_=b.step(policy(x)[:,:6])
                    hits+=active*f
                    band+=active*f*(hits>5)*(abs(z-.30)<=.05)
                    h+=active*f*(hits==10)*z
                    active*=((1-d)*(hits<10))
                a=t.cat([hits,band,h],1).cpu().numpy()
                key=source+'_'+name+('_80' if e else '_range')
                results[key]=a
                print(key,int(sum(a[:,0]>=10)),int(sum(a[:,1]==5)),round(float(np.median(a[a[:,0]==10,2]))*100,1),flush=True)
                np.savez_compressed('transfer.npz',**results)

if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()):test()
