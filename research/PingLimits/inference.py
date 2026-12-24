"""CPU inference without PyTorch for the Sorbonne RGB workers."""
import numpy as np
from stroke import LAGS,WIDTH
def infer(m,h):
    if m is None:return np.zeros(6)
    def linear(prefix,x):
        return np.einsum('ij,...j->...i',m[prefix+'.weight'],x)+m[prefix+'.bias']
    if '0.pos' in m:
        tok=linear('0.embed',h[list(LAGS)])+m['0.pos'][0]
        q=linear('0.q',tok[0]).reshape(1,2,16)
        kv=linear('0.kv',tok).reshape(len(LAGS),2,2,16)
        s=(q*kv[:,0]).sum(-1)*.25
        w=np.exp(s-s.max(0))
        f=((w/w.sum(0))[:,:,None]*kv[:,1]).sum(0).reshape(-1)
        cur=tok[0]+linear('0.proj',f)
        z=(cur-cur.mean())/np.sqrt(cur.var()+1e-5)*m['0.norm.weight']+m['0.norm.bias']
        x=np.r_[h[0],z+linear('0.ff.2',np.tanh(linear('0.ff.0',z)))]
        layers=[1,3,5]
    else:
        x=h[0] if m['0.weight'].shape[1]==WIDTH else h[list(LAGS)].reshape(-1)
        layers=[0,2,4]
    for j in layers:
        y=linear(str(j),x)
        x=np.tanh(y)
    assert np.isfinite(y).all()
    return y[:6]
