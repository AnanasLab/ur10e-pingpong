"""Exercise the public observation-to-action entry with the correct simulated fixture."""
from bench import *
from entry import policy
with Task(False,width=.0285) as t:
    wrap(t)
    o=t.reset();p=t.e
    for _ in range(36):
        u,g=policy(o);assert u.shape==(6,) and np.isfinite(u).all() and g==.0285
        o=p.step(u,g)
        assert not o['motion_blocked']
    assert t.touch and p.scene.pinched
    print('Observation/action interface OK, first impact',t.touch[0][0])
