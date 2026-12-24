from pathlib import Path
p=Path('sim.cu')
s=p.read_text().replace('    out[3]=1;', '''    // 1=fall (terminal), 2=artificial cutoff. Pack the last observation before resetting.
    bool fall=a.x.z<actual(fk(m,a.q,a.v,true),a).p.z-.078f;
    out[3]=(fall || !a.active || validation)?1:2;''').replace('if(validation)a.started=-1;else init(a,table,nullptr);','''if(validation)a.started=-1;
    else if(out[3]==2){observe(a,end);a.started=2;}
    else init(a,table,nullptr);''').replace('else for(int j=0;j<314;j++)x[j]=0;', '''else for(int j=0;j<314;j++)x[j]=0;
 if(a.started==2){init(a,mounts,nullptr); start[i]=1;}''')
p.write_text(s)
p=Path('train_cuda.py')
s=p.read_text().replace("net=network('start.npz')","""net=network('start.npz')
anchor=network('start.npz').requires_grad_(False)
value_net=network('start.npz')
beta=.10
warm_end=deadline-540
def value(x):return value_net(x)[:,6]
""").replace("dict(params=net[5].value.parameters(),lr=2.0e-4),","""dict(params=value_net[5].value.parameters(),lr=2.0e-4),
                  dict(params=[p for k,p in value_net.named_parameters() if not k.startswith("5.") and k!="cross"],lr=1.5e-5),""").replace('dict(model=state,step','dict(model=state,critic=value_net.state_dict(),step')
s=s.replace('TR=buf(H,N,4)','''TR=buf(H,N,4)
R=buf(H+1,N,6)
V=buf(H,N)
boot=buf(H,N)
def gae_step(r,code,v,g,base,active):
    return (r+(code!=1)*v+.985*(code==0)*g-base)*active
''').replace('Y[0].copy_(net(X[0]))','Y[0].copy_(net(X[0]));R[0].copy_(anchor(X[0])[:,:6])').replace('y=net(world.x);','V[i].copy_(value(world.x));R[i+1].copy_(anchor(world.x)[:,:6]);y=net(world.x);').replace('v=net(world.x)[:,6]','v=value(world.x)')
s=s[:s.index('        continuing=')] + '''        code=TR[i,:,3]
        boot[i].copy_((code==2)*v)
        g=gae_step(TR[i,:,2],code,v,g,V[i],TR[i,:,0])
        v=V[i];adv[i].copy_(g);target[i].copy_(v+g)
''' + s[s.index('    weight=TR'):]
s=s.replace('mix5_100_v3','bootstrap_kl_v4').replace('train_caps=[5,100]','train_caps=[5,100],kl_beta=beta,warm_end=warm_end')
s=s.replace('def update():','''rf=R.flatten(0,1)
def update(warm):''')
s=s.replace('            critic=(w*(y[:,6]-tf[ix]).square()).sum()/n\n            loss=actor+.25*critic','''            critic=(w*(value(xf[ix+N])-tf[ix]).square()).sum()/n
            # Conditional KL for AR(1) exploration, evaluated at the same previous action.
            d=y[:,:6]-rf[ix+N]
            z=t.where(first[ix].bool(),d,(d-rho*(yp[:,:6]-rf[ix]))/innovation)
            ls=net[5].log_std-anchor[5].log_std
            kl=.5*(t.expm1(2*ls)-2*ls+(z*t.exp(-anchor[5].log_std)).square()).sum(1)
            reg=(kl*w).sum()/n
            loss=.25*critic if warm else actor+.25*critic+beta*reg''').replace('>.2)).sum()/n]))','>.2)).sum()/n,reg.detach()]))')
s=s.replace('check(0)\nwhile','''check(0)
warm=True
while''').replace('    diag=update()','''    if warm and time.time()>=warm_end:
        warm=False
        assert all(t.equal(p,q) for p,q in zip(net.parameters(),anchor.parameters()))
        log(phase='warm_end',update=step,actor_identical=True,elapsed=time.monotonic()-wall)
        save('warm',step)
        check(step)
    diag=update(warm)''').replace("log(phase='train',short_max","""log(phase='train',warm=warm,cut=int((TR[:,:,3]==2).sum()),boot_mean=float(boot.sum()/(TR[:,:,3]==2).sum().clamp_min(1)),short_max""")
p.write_text(s)

