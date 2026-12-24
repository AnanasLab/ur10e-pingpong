from winter150 import *
b=Bench(episode(0));m=b.m;d=b.d;b.cfg.update(offset_mm=[0]*3,deg=[0]*3)
st=b.step
def step(q):
 st(q);k=round(b.d.time/.008)
 if k in [1,2,5,10,20,40,60,80,95,98,99,100,101,103,116]:
    print(k,np.round((b.racket.qpos[:3]-FACE)*1e3,3),Rot.from_matrix(b.R).as_euler('xyz',degrees=True).round(2),np.round((b.q-Q)*1e3,2),set(m.geom(c.geom2).name for c in d.contact))
b.step=step
b.grip()
