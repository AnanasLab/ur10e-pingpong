"""Feed the trained tiny attention policy with measured and planned arm states."""
from pathlib import Path
import hashlib,json,numpy as np
import stroke
from sorbonne_control.control import jac, poses
D=Path(__file__).resolve().parent
cfg=json.loads((D/'arm.json').read_text())
ZERO=np.array(cfg['zero'])
Q=np.array(cfg['q'])
DELTA=np.array(cfg['offset'])-np.array(cfg['links'][8])[:3,3]
stroke.configure(6,True)

def blade(frames):
    tcp=frames['tcp']
    R=tcp[:3,:3]
    shift=R@DELTA
    J=jac(frames)
    J[:3]+=np.cross(J[3:].T,shift).T
    return tcp[:3,3]+shift-ZERO,R,J

class Policy:
    def __init__(self, *, calibrated=False):
        name, expected = (
            ('selected.npz', '0cfdd28044551c2af1045cd4a3879ec18d81e9153a52dcfa8f10a4b685d28617')
            if calibrated else
            ('best.npz', 'f13be6f5bd09272a5fda34a4dc278b69e26bbc458d26e2c3aa92a6a6f5a70034')
        )
        self.lead = .115 if calibrated else .070
        f = D/name
        if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            raise ValueError('Unexpected policy')
        with np.load(f,allow_pickle=False) as z:self.w={k:z[k].astype(np.float64) for k in z.files}
        self.reset()
    def reset(self):
        self.stack=np.zeros((36,36),np.float32)
        self.plan=np.zeros((1,2))
        self.prev=np.zeros((1,6))
    def net(self,u):
        w=self.w
        def linear(k,x):return np.einsum('...i,ji->...j',x,w[k+'.weight'])+w[k+'.bias']
        tokens=linear('0.embed',u)+w['0.pos'][0]
        now=tokens[0]
        q=linear('0.q',now).reshape(2,16)
        k,v=linear('0.kv',tokens).reshape(8,2,2,16).transpose(1,0,2,3)
        logits=(q*k).sum(-1)*.25
        e=np.exp(logits-logits.max(0))
        h=now+linear('0.proj',((e/e.sum(0))[:,:,None]*v).sum(0).ravel())
        h=(h-h.mean())/np.sqrt(h.var()+1.e-5)*w['0.norm.weight']+w['0.norm.bias']
        h+=linear('0.ff.2',np.tanh(linear('0.ff.0',h)))
        a=linear('5',np.tanh(linear('3',np.tanh(linear('1',np.r_[u[0],h])))))
        return np.tanh(a[:6])
    def evaluate(self,x,dq,c,ts,track):
        p,R,J=blade(poses(x))
        ref,_,K=blade(c.frames)
        B=stroke.basis(R[None])
        now=np.array([[ts]])
        tr=np.asarray(track,dtype=float).reshape(1,11)
        if not np.isfinite(tr).all():raise ValueError('nonfinite track')
        self.plan=stroke.timing(self.plan,tr[:,10:11]>.5,tr[:,5:6],tr[:,8:9],now)
        obs=stroke.observation(p[None],B,(J[:3]@dq)[None],ref[None],(K[:3]@c.v[:6])[None],tr,self.plan,now,self.prev,lead=self.lead)
        self.stack[1:]=self.stack[:-1].copy()
        self.stack[0]=obs[0]
        self.prev=self.net(self.stack[list(stroke.LAGS)])[None]
        cmd=stroke.command(p[None],B,ref[None],tr,self.plan,now,self.prev,lead=self.lead)[0]
        if not np.isfinite(cmd).all():raise ValueError('nonfinite action')
        return cmd
