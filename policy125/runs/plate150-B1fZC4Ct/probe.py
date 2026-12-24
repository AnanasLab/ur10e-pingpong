import os
os.environ.update(BLADE='plate',SUB='8')
from plant import *
from plate import FACE
p=Plant();m=p.m;d=p.d
print('state',d.qpos[13:],d.ncon,m.npair,m.pair_solref[-1])
for k in range(d.ncon):
 c=d.contact[k];print(m.geom(c.geom1).name,m.geom(c.geom2).name,round(c.dist,6))
for k in range(160):
 p.ball.qpos[:3]=FACE+[0,0,.4];p.ball.qvel[:]=0
 p.step(m.key_qpos[0,:6])
 if k in [10,60,159]:print(k,p.racket.qpos,d.ncon)
