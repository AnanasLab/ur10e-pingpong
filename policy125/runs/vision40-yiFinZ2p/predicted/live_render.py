"""Offscreen RGB only. Each instance is owned by one renderer. Reuse episode camera profiles."""
import time,os
import framebus
from generate import *
ix=int(os.environ['WORKER']);w=int(os.environ['WORKERS'])
N=framebus.wait_ready()
tick,reply,poses,images=framebus.create(N)
d=dict(np.load('traj.npz'))
presets={}
for i in range(2120,2120+N):
    rng=np.random.default_rng([78429,i])
    R0=Rotation.random(random_state=rng).as_matrix()
    presets[i]=R0,[profile(rng,False) for _ in range(3)]
slots=np.arange(ix,N,w);total=0
two=int(os.getenv('SAMPLES','1'))==2
with setup() as task:
    print('worker_ready',ix,flush=True)
    while True:
        block=tick[slots].copy()
        if np.any(block<0):break
        batch=np.flatnonzero(block!=reply[slots])
        if not len(batch):
            time.sleep(.0007);continue
        for j in batch:
            slot=int(slots[j]);r=poses[slot].copy();i=int(r[0]);step=int(r[1])
            row=r[2:17].copy();G=d['grip'][i]
            R0,profiles=presets[i]
            rng=np.random.default_rng([340718,i,step])
            exp=rng.uniform(.002,.013)
            rot=Rotation.from_rotvec(row[12:15]*(step+1)*.016).as_matrix()@R0
            pics=[]
            for dt in ((-exp*.25,exp*.25) if two else (0,)):
                a=row.copy();a[:6]+=dt*r[17:23]
                a[6:9]+=dt*a[9:12]
                pics.append(replay(task,a,G,d['side'][i],rot,False,False)[0])
            for v,name in enumerate(NAMES):
                x,y,s=WINS[v]
                base=pics[0][name][y:y+s,x:x+s]
                if two:base=cv.addWeighted(base,.5,pics[1][name][y:y+s,x:x+s],.5,0)
                im,m,q=augment(base,np.zeros((s,s),'uint8'),rng,profiles[v],False)
                # Mild camera compression. Never use simulator IDs to gate recognition.
                im=cv.imdecode(cv.imencode('.jpg',im[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,q])[1],cv.IMREAD_COLOR)[:,:,::-1]
                images[slot,v,:s,:s]=im
            reply[slot]=block[j];total+=1
    print('render_done',ix,total,flush=True)
