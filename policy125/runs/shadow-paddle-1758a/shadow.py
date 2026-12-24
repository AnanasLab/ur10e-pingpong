"""Live detector and frozen policy, inside a networkless container. Fixed pose. No robot IO."""
import cv2 as cv, numpy as np, torch as t,sys,time,json
from pathlib import Path
from vision import Reader,WINDOWS
from camera import Cameras
from entry_gate import bootstrap
import train,stroke
cv.setNumThreads(1);t.set_num_threads(1)
clock=time.monotonic
@t.inference_mode()
def main(sec):
    net=Reader('vision.pt','cuda')
    train.ARCH='tiny';stroke.configure(6,True)
    policy=train.net('cpu').eval()
    with np.load('best.npz') as z:policy.load_state_dict({k:t.tensor(z[k]) for k in z.files})
    cam=Cameras('cpu')
    F=train.Fast(1,device='cpu')
    R=F.arm.fk(F.arm.q)[5]
    B=stroke.basis(R)
    assert abs(B[0,2,2]-1)<.01 and abs(stroke.NOMINAL_E-.78)<1e-6
    z=t.zeros(1,3); state=t.zeros(1,36,36); prev=t.zeros(1,6); plan=t.zeros(1,2)
    for _ in range(20):
        net.batch([np.zeros((s,s,3),np.uint8) for x,y,s in WINDOWS])
        policy(state[:,stroke.LAGS].flatten(1))
    Path('ready').touch()
    end=clock()+45
    while not Path('live').exists():
        if clock()>end:raise TimeoutError('camera')
        time.sleep(.03)
    im=np.memmap('frames',mode='r',shape=(3,8,320,320,3),dtype=np.uint8)
    tm=np.memmap('stamps',mode='r',shape=(3,8),dtype=np.float64)
    start=clock()
    last=np.zeros(3)
    pending=[]; packets=[];running=False;deadline=0;tick=0;report=0
    n=0;trigger=0;best=0
    with open('shadow.jsonl','x',buffering=1) as f:
        while clock()-start<sec:
            now=clock()-start
            if now<tick:
                time.sleep(min(.002,tick-now));continue
            tick=max(tick+.016,now+.003)
            batch=[];labels=[]
            for j,(x,y,s) in enumerate(WINDOWS):
                i=tm[j].argmax();stamp=tm[j,i]
                if stamp<=last[j] or clock()-stamp>.04:continue
                rgb=im[j,i,:s,:s].copy()
                if tm[j,i]!=stamp:continue
                batch.append(rgb);labels.append((j,stamp-start));last[j]=stamp
            if not labels:time.sleep(.001);tick=now+.001;continue
            boxes,_=net.batch(batch)
            items=[]
            for (j,ts),bb in zip(labels,boxes):
                x,y,s=WINDOWS[j];u,v,w,h,c=map(float,bb[0])
                good=c>=.25 and min(u-w/2,v-h/2,s-u-w/2,s-v-h/2)>1.5
                items.append([j,ts,u+x-.5,v+y-.5,c,float(bb[1,4]),good])
            # Earliest usable pair. Accept only frames already received, use each once.
            for item in sorted(items,key=lambda a:a[1]):
                if not item[-1]:continue
                for other in sorted(pending,key=lambda a:abs(a[1]-item[1])):
                    if item[0]==other[0] or abs(item[1]-other[1])>.0083334:continue
                    uv=t.zeros(1,3,2);vis=t.zeros(1,3,dtype=t.bool);ts=t.zeros(1,3)
                    for j,stamp,u,v,*rest in [item,other]:
                        uv[0,j]=t.tensor([u,v]);vis[0,j]=True;ts[0,j]=stamp
                    row=cam.pair(uv,vis,cam.T[None,:,:3],ts-.070,ts)
                    if row[0,4].isfinite():
                        pending.remove(other)
                        packets.append(row[0].clone());break
                else:pending.append(item)
            pending=[item for item in pending if now-item[1]<.035]
            packets=packets[-26:]
            ts=clock()-start
            hist=t.zeros(1,26,5);hist[:,:,4]=float('inf')
            if packets:hist[0,:len(packets)]=t.stack(packets[::-1])
            at=t.tensor([[ts]],dtype=t.float32)
            track,launch,_=bootstrap(hist,at,t.tensor([[running]]),'up')
            launched=bool(launch.item())
            if launched:
                running=True;trigger+=1;deadline=ts+.65
                packets=[a for a in hist[0].flip(0) if a[4].isfinite()]
                plan.zero_();state.zero_();prev.zero_()
            ok,pred,vel,xy,eta,age,num=track
            row=dict(t=ts,items=items,launch=launched,valid=bool(ok.item()))
            if running:
                data=t.cat([pred,vel,xy,eta,age,ok.float()],1)
                plan=stroke.timing(plan,ok,vel[:,2:3],eta,at)
                obs=stroke.observation(z,B,z,z,z,data,plan,at,prev)
                state=t.cat([obs[:,None],state[:,:-1]],1)
                a=policy(state[:,stroke.LAGS].flatten(1))[:,:6].tanh()
                cmd=stroke.command(z,B,z,data,plan,at,a)
                assert cmd.isfinite().all()
                row.update(xy=xy[0].tolist(),eta=eta.item(),cmd=cmd[0].tolist(),action=a[0].tolist(),n=num.item())
                prev=a
                if launched:print('TRIGGER',round(ts,3),'eta',round(eta.item(),3),'xy mm',np.round(xy[0].numpy()*1000))
                if ts>=deadline or (plan[0,0]>0 and ts>=plan[0,0]):
                    running=False;packets=[];pending=[]
            row['end']=clock()-start
            f.write(json.dumps(row)+'\n');n+=1
            if ts>=report:
                print('LIVE',round(ts,1),'of',sec,'iterations',n,'events',trigger,'camera ages ms',np.round((clock()-last)*1000))
                report+=5
    print('DONE',n,trigger)
try:main(float(sys.argv[1]))
finally:Path('finished').touch()
