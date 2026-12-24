"""Small deterministic tests for both the transport and the observation API."""
from channel import Channel
from entry import make_controller
from task import Q
import numpy as np

def test_transport():
    trace=[74.25,41.125,120.0,28.]
    link=Channel(lambda i,t:trace[i])
    for i,stamp in enumerate([20.,36.,52.,68.]):link.put(stamp,i)
    assert link.sample(77.) is None
    assert link.sample(77.125)==(36.,1)
    assert link.sample(95.)==(36.,1)
    assert link.sample(96.)==(68.,3)
    assert link.sample(200.)==(68.,3)
def test_observation():
    p=make_controller()
    q=Q.copy();image=np.zeros((240,424,3),dtype='uint8')
    o=dict(q=q,dq=np.zeros(6),gripper_width=.0285)
    frame=lambda t:(t,q.copy(),image)
    for t,batch in [(.090,[.020]),(.106,[.052]),(.114,[.036]),(.122,[.036]),(.130,[])]:
        p.policy(dict(o,time=t,frames=list(map(frame,batch))))
    assert p.used==[[.090,.020],[.114,.036],[.114,.052]]
    assert abs(p.path[-1][0]-.2)<1e-10
    p.policy(dict(o,time=.138,image_timestamp=.068,q_image=q,image=image))
    assert p.used[-1]==[.138,.068]
    try:p.policy(dict(o,time=.146,image_timestamp=.154,q_image=q,image=image))
    except ValueError:pass
    else:raise AssertionError('Future frame accepted')
    for ts in [.154,.162,.170,.178,.186]:
        p.policy(dict(o,time=ts,frames=[frame(.116)] if ts==.154 else []))
    assert p.used[-1]==[.186,.116]
    p.reset();assert p.used==[] and not p.buffer and p.pending is None
if __name__=='__main__':
    test_transport();test_observation()
    print('Timestamp and out-of-order tests passed')
