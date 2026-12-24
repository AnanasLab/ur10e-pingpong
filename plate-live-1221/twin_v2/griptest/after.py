from test import *
pivot=np.array([0,.051395,-.02508])
for a in [-6,6]:
 R=Rotation.from_euler('x',a,degrees=True).as_matrix()
 H=np.eye(4);H[:3,:3]=R;H[:3,3]=FACE+[0,-.010,0]+pivot-R@pivot
 M=np.linalg.inv(real.tool(Q))@H
 d=root/f's_X_{a:+}'
 x=np.load(d/'1/sim/mount.npz')
 q=real.solve(Q,attach(x['q'],x['x'],x['R']))
 W=real.tool(q)@M
 print(a,real.tilt(W[:3,:3]))
 frames=render(q,WIDTH,W)
 (d/'2').mkdir(exist_ok=True)
 for j,img in enumerate(frames[0]):cv2.imwrite(str(d/f'2/{j}.png'),img[:,:,::-1])
