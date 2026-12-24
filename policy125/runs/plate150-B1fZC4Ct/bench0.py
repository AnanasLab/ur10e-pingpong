from winter150 import *
print(fingers())
for i in [-1,0,1,2,3,4,5,6,7]:
 c=episode(i+1)
 if i<0:c.update(offset_mm=[0]*3,deg=[0]*3)
 b=Bench(c);ok=b.grip()
 print(i,ok,np.round(c['offset_mm'],1),np.round((b.racket.qpos[:3]-FACE)*1000,2),np.round(Rot.from_matrix(b.R).as_euler('xyz',degrees=True),2),b.d.ncon)
 for k in range(50):b.advance()
 print('settled',b.supported(),np.round((b.racket.qpos[:3]-FACE)*1000,2))
 b.close()
