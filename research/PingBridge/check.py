import numpy as np,json,time
from model import *
from adapter import *
import torch as t
import sys
sys.path.insert(0,str(D.parent/'PingRestitution/raised'))
import train,arm
t.set_num_threads(1)
train.ARCH='tiny'
model=train.net('cpu').eval()
policy=Policy()
model.load_state_dict({k:t.tensor(a) for k,a in policy.w.items()})
rng=np.random.default_rng(72)
test=rng.normal(size=(512,8,36)).astype('f')
with t.inference_mode():
 truth=model(t.tensor(test.reshape(-1,288)))[:,:6].tanh().numpy()
 err=abs(truth-np.array([policy.net(u) for u in test])).max()
 print('max action error',err)
 assert err<1e-4
 ref64=model.double()(t.tensor(test.reshape(-1,288),dtype=t.float64))[:,:6].tanh().numpy()
 err64=abs(ref64-np.array([policy.net(u) for u in test])).max()
 print('float64 max action error',err64)
 assert err64<1e-10
 a=arm.Arm(1,'cpu')
 for q in Q+rng.normal(size=(100,6))*.025:
    x=feedback(q,175)
    F=a.fk(t.tensor(q[None],dtype=t.float32))
    p,R,J=blade(poses(x))
    for A,B in [(p,F[0][0]),(R,F[5][0]),(J,F[2][0])]:
        assert abs(A-B.numpy()).max()<2e-6
b=Bridge()
try:
 x=feedback(Q,175)
 for i in range(1,6):
    b.reset(x)
    stream=Replay(i)
    c=b.controller
    t0=time.monotonic();steps=0
    for j in range(150):
        packet=stream(None,j*.008)
        if packet is None:break
        z=b.drive(c.x,c.v[:6],packet)
        assert np.all(z==c.x[:6]) and c.x[6]==x[6] and max(abs(c.v[:6]))<=.15
        steps+=1
    assert b.calls>12 and steps<130
    print('trial',i,'decisions',b.calls,'steps',steps,'avg ms',(time.monotonic()-t0)*1000/steps)
 b.reset(x)
 b.drive(x,np.zeros(6),(0.,stream.seq[0]['track']))
 for test in [lambda:b.drive(x,np.zeros(6),(.1,stream.seq[1]['track'])),lambda:b.drive(x,np.zeros(6),False,deadline=0.),lambda:b.reset(x+.01),lambda:b.drive(x+.1,np.zeros(6),False)]:
    try:test()
    except (RuntimeError,TimeoutError,ValueError) as e:print('rejected',e)
    else:raise AssertionError()
finally:b.close()
