"""NumPy export of the j9u64 Tiny network, for simulation replay only."""
import numpy as np
from pathlib import Path
def evaltiny(obs,z):
 def layer(key,x):return x@z[key+'.weight'].T+z[key+'.bias']
 raw=np.asarray(obs,dtype=np.float32).reshape(-1,314)
 u=raw[:,:288].reshape(-1,8,36)
 tokens=layer('0.embed',u)+z['0.pos'];now=tokens[:,0]
 q=layer('0.q',now).reshape(-1,1,2,16)
 k,v=np.moveaxis(layer('0.kv',tokens).reshape(-1,8,2,2,16),2,0)
 w=(q*k).sum(-1)*.25
 w=np.exp(w-w.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
 h=now+layer('0.proj',(w[:,:,:,None]*v).sum(1).reshape(-1,32))
 h=(h-h.mean(-1,keepdims=True))/np.sqrt(h.var(-1,keepdims=True)+1e-5)
 h=h*z['0.norm.weight']+z['0.norm.bias']
 f=h+layer('0.ff.2',np.tanh(layer('0.ff.0',h)))
 x=np.concatenate([u[:,0],f],1)
 features=np.tanh(layer('3',np.tanh(layer('1',x))))
 zhead=np.concatenate([features,raw[:,288:]],1)
 y=np.concatenate([layer('5.actor',zhead),layer('5.value',zhead)],1)
 y[:,:6]+=(raw[:,306:308]*raw[:,312:313])@z['cross'].T
 return y


