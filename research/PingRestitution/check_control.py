"""Pure simulation: known estimated tool frame, no command or hardware APIs."""
from pathlib import Path
import time,json,sys,numpy as np
import torch as t
import arm,train,stroke,fast
from pose import normal,target
from collections import Counter
train.ARCH='tiny'
stroke.configure(6,True)
t.backends.cuda.matmul.allow_tf32=False

class VirtualTool(arm.Arm):
    # FK for the estimated paddle. The camera and wrist retain their true physical poses.
    def fk(self,q):
        p,n,J,C,tcp,R=super().fk(q)
        if not hasattr(self,'correction'):return p,n,J,C,tcp,R
        B=stroke.basis(R)
        delta=arm.mv(B,self.offset)
        R2=B@self.correction@self.W.T
        Jp=J[:,:3]+t.cross(J[:,3:],delta[:,:,None].expand(-1,-1,6),dim=1)
        return p+delta,-R2[:,:,1],t.cat([Jp,J[:,3:]],1),C,tcp-delta,R2
    def align(self,guess,G):
        # Simulated preparation at rest, ahead of release. No physical path is generated.
        self.W=t.tensor([[1,0,0],[0,0,-1],[0,1,0]],device=self.q.device,dtype=self.q.dtype)
        target_R=self.fk(self.q)[5].clone()
        n=t.tensor(normal(guess),device=self.q.device,dtype=self.q.dtype)
        self.offset=t.as_tensor(guess[:,2:5]/1000,device=self.q.device,dtype=self.q.dtype)
        a,b,c=n.T
        i=t.stack([1-a*a/(1+c),-a*b/(1+c),-a],1)
        j=t.stack([-b*a/(1+c),1-b*b/(1+c),-b],1)
        self.correction=t.stack([i,j,n],2)
        # Exact re-expression of the original physical contact in the estimated frame.
        body=G.clone()
        body[:,:3]=arm.mv(self.correction.transpose(1,2),G[:,:3]-self.offset)
        body[:,3:6]=arm.mv(self.correction.transpose(1,2),G[:,3:6])
        for _ in range(6):
            p,_,J,_,_,R=self.fk(self.q)
            w=.5*t.cross(R,target_R,dim=1).sum(2)
            self.q+=t.linalg.solve(J,t.cat([-p,w],1).unsqueeze(-1)).squeeze(-1)
        F=self.fk(self.q);raw=super().fk(self.q)
        assert float(F[0].abs().max())<3e-6 and float(abs(F[5]-target_R).max())<3e-6
        assert float(abs(self.q-self.q0).max())<.32
        for i,j in zip(fast.face(F,body),fast.face(raw,G)):
            assert float(abs(i-j).max())<3e-6
        self.planq.copy_(self.q)
        return body

def build(device,weights='initial.npz'):
    model=train.net(device).eval()
    with np.load(weights) as z:model.load_state_dict({k:t.tensor(z[k],device=device) for k in z.files})
    return model
def begin(ids,guess,device,D):
    count=len(ids)
    fast.Arm=VirtualTool
    t.manual_seed(459761)
    e=fast.Fast(count,device=device)
    def data(v):return t.as_tensor(v,dtype=t.float32,device=device)
    saved=data(D['grip'][ids])
    e.params.copy_(data(D['params'][ids]))
    e.arm.limit.copy_(data(D['acc'][ids]))
    e.body.copy_(data(D['state'][ids,0,6:15]))
    if guess is not None:
        good=np.isfinite(guess).all(1)&(np.linalg.norm(guess[:,:2],axis=1)<=6)&(np.linalg.norm(guess[:,2:5],axis=1)<=20)
        guess=np.where(good[:,None],guess,0.)
        e.grip.copy_(e.arm.align(guess,saved))
    else:e.grip.copy_(saved)
    e.empty=e.observe(e.arm.fk(e.arm.q),e.arm.fk(e.arm.planq),t.zeros(count,6,device=device),e.tick)
    e.obs.copy_(e.empty)
    return e
def run(ids,guess,model,device,D,reader=None,record=False):
    e=begin(ids,guess,device,D)
    history=t.zeros(len(ids),max(stroke.LAGS)+1,stroke.WIDTH,device=device)
    history[:,0]=e.obs
    lags=t.tensor(stroke.LAGS,device=device)
    active=t.ones(len(ids),device=device,dtype=t.bool)
    count=t.zeros(len(ids),device=device)
    band=t.zeros_like(count);valid=t.zeros_like(count);steps=t.zeros_like(count)
    if reader is not None:
        def render(x,T):
            return reader.get(e.arm.q,x,active,step)
        e.cam.project=render
        # The RGB model supplies the measured pixels. The image already contains the errors.
        e.cam.sigma.zero_()
        e.params[:,9:15].zero_()
        pair=e.cam.pair
        def take(uv,seen,T,ts,delivery):
            return pair(reader.uv,seen,T,ts,delivery)
        e.cam.pair=take
    for step in range(625):
        action=model(history.index_select(1,lags).flatten(1))[:,:6]
        obs,r,done,hit,h,g=e.step(action)
        history=t.cat([obs[:,None],history[:,:-1]],1)
        hit=(hit[:,0]>0)&active
        count+=hit
        band+=hit&(count>5)&(abs(h[:,0]-.30)<=.05)
        valid+=active*g[:,0];steps+=active
        active&=(done[:,0]<.5)&(count<10)
        if (step+1)%10==0 and not active.any():break
        if reader is not None and step%30==0:print('RGB',step,int(active.sum()),round(time.time()-reader.start,2),flush=True)
    arr=t.stack([count,band,valid,steps],1).cpu().numpy()
    return dict(n=len(ids),ge1=int(sum(arr[:,0]>=1)),ge5=int(sum(arr[:,0]>=5)),ge10=int(sum(arr[:,0]>=10)),stable=int(sum(arr[:,1]==5)),valid=float(arr[:,2].sum()/arr[:,3].sum()),counts=arr[:,0].astype(int).tolist())
@t.inference_mode()
def main(folder,device):
    t.set_num_threads(2)
    D=dict(np.load('traj.npz'))
    estimates=dict(np.load(folder/('all.npz' if (folder/'all.npz').exists() else 'estimates.npz')))
    model=build(device)
    tests=['test','stress','geometry4','geometry5','geometry6','geometry7'] if 'test' in estimates['part'] else ['val']
    out={}
    for name in tests:
        ix=estimates['part']==name
        if not ix.any():continue
        ids=estimates['ids'][ix];y=estimates['Y'][ix];pred=estimates['selected'][ix]
        assert np.allclose(y,np.stack([target(G) for G in D['grip'][ids]]))
        out[name]=dict(ids=ids.tolist())
        for way,guess in [('unaligned',None),('angle',np.c_[pred[:,:2],pred[:,2:]*0]),('learned',pred),('oracle',y)]:
            data=run(ids,guess,model,device,D)
            out[name][way]=data
            print(name,way,{k:v for k,v in data.items() if k!='counts'},flush=True)
        (folder/'control.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
