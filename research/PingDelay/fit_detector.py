from pixels import *
from pathlib import Path
src=Path('pixels.py').read_text()
D=np.load('focal.npz')
ims=np.zeros((len(D['rgb']),240,424,3),'u1')
ims[:,:,100:326]=D['rgb']
xyz=D['p']
r=np.linalg.norm(xyz,axis=1)
for bias in range(-1,6):
 for bmin in [96,116]:
    code=src.replace('inRange(delta,2,55)',f'inRange(delta,{bias},55)').replace('inRange(blue,96,255)',f'inRange(blue,{bmin},255)')
    exec(code)
    ROOM_COLOR=True
    a=np.stack([detect(x) for x in ims])
    valid=np.isfinite(a[:,3])&(r<.37)
    err=(r[valid]-a[valid,3])*1000
    angular=np.linalg.norm(a[valid,:3]-xyz[valid]/r[valid,None],axis=1)*r[valid]*1000
    print(bias,bmin,valid.sum(),np.round(np.percentile(err,[5,50,95]),2),np.round(np.percentile(angular,[50,95]),2))
