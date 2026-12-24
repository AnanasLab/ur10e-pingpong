from adapt import *
E=[.8033366531368168,.7434452768373834,.7290771122441732,.6920249601970222,.587939590231776]
@t.no_grad()
def evaluate(model,variant,lead):
    stroke.LEAD=lead
    per=2048
    n=len(E)*per
    b=Batch(n,seed=33215)
    env=b.env
    env.grip.zero_()
    env.grip[:,5]=1
    env.params[:,0]=t.tensor(E,device='cuda').repeat_interleave(per)
    env.params[:,3]=0
    env.body[:,:2]*=.4
    env.body[:,3:5]*=.37
    initial=t.cat([env.body,env.grip,env.params],1).clone()
    x=b.obs
    active=t.ones_like(env.tick)
    hits=t.zeros_like(active)
    heights=t.zeros(n,11,device='cuda')
    for j in range(430):
        if variant=='passive':env.running.zero_()
        x,r,d,f,z,g=b.step(model(x)[:,:6])
        fresh=active*f
        hits+=fresh
        heights.scatter_add_(1,hits.long().clamp(max=10),fresh*z)
        active*=((1-d)*(hits<10))
    h=hits.flatten().cpu().numpy()
    ht=heights.cpu().numpy()[:,1:]
    np.savez(variant+'.npz',hits=h,heights=ht,setup=initial.cpu().numpy())
    for k,e in enumerate(E):
        a=h[k*per:(k+1)*per]
        print(json.dumps(dict(variant=variant,e=e,mean=float(a.mean()),ge4=int((a>=4).sum()),ge5=int((a>=5).sum()),ge10=int((a>=10).sum()),n=per)))
with t.cuda.stream(t.cuda.Stream()):
    model=net()
    os.mkdir('measured')
    os.chdir('measured')
    for variant,path,lead in [('passive','../initial.npz',.07),('prior','../initial.npz',.07),('tuned','../run/selected.npz',.115)]:
        load(model,path)
        evaluate(model,variant,lead)
    print(json.dumps(compare('prior','tuned')))
