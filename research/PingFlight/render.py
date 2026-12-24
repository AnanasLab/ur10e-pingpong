"""Use the Sorbonne Lab room renderer for prescribed trajectories with exact timestamps."""
import sys,time
sys.path.insert(0,'common')
from experiment import *
from exact import Task,render_on
from rig import NAMES,configure,ik,Q,P
from sorbonne.model import cameras
from collections import deque
def run(first,count,name='rays',detector=detect):
    configure();p0=P.copy();root=Path(name);root.mkdir(exist_ok=True)
    begin=time.time()
    with Task(False,width=.0285,d=25) as task:
        render_on(task,NAMES)
        sc=task.e.scene
        for i in range(first,first+count):
            _,xy,_,_=flight(i,'arc',.30)
            P[:]=p0+np.r_[xy,0];Q[:]=ik(P)
            task.reset([.45,.33,.11])
            # The racket is a free object. Move the initial grasp together with the hand.
            links=task.e.controller.frames
            ob=sc.truth['objects']
            ob['racket']['pose'][:3,3]=P+[0.,.129,-.006]
            T=np.array([cameras(links)[k] for k in NAMES])
            T[:,:3,3]-=p0
            def frame(x):
                ob['ball']['pose'][:3,3]=p0+x
                return sc.capture(links,ob)
            neutral=frame([.64,.30,.05])
            blank={(j,s):resize(neutral[n],j,s) for j,n in enumerate(NAMES) for s in set(v[int(j!=0)] for v in MODES.values())}
            phases=np.random.default_rng([231,i]).permutation(3)
            for m,(kind,h) in enumerate(CASES):
                a,arm,e,k=flight(i,kind,h)
                buf=[deque(maxlen=6) for j in range(3)]
                rows=[]
                for n,t in enumerate(np.arange(0,a[-1,0],DT)):
                    xyz=np.array([np.interp(t,a[:,0],a[:,q]) for q in (1,2,3)])
                    imgs=frame(xyz)
                    for j,cam in enumerate(NAMES):
                        buf[j].append(imgs[cam].copy())
                        if n%3!=phases[j] or n<2:continue
                        for count in ([1,3,6] if not j else [1,3]):
                            if n+1<count:continue
                            ts=t-(count-1)*DT*.5
                            im=buf[j][-1] if count==1 else np.mean(list(buf[j])[-count:],axis=0,dtype=np.float32).astype('uint8')
                            for size in set(v[int(j!=0)] for v in MODES.values()):
                                if (count==6 and size[0]==424) or (count==3 and size[0]==640 and not j):continue
                                if (size[0]==1280 or (size[0]==640 and not j)) and n//3%2:continue
                                image=resize(im,j,size)
                                uv=detector(image,blank[j,size],j,size)
                                rows.append([n,ts,j,*size,count,*uv])
                                if i==0 and m==4 and count==3 and size[0] in (424,848) and n//3==6:
                                    cv.imwrite(f'{name}/{cam}.jpg',image[:,:,::-1])
                np.savez_compressed(root/f'{i}-{m}.npz',data=rows,a=a,arm=arm,e=e,k=k,T=T)
                print(i,m,len(rows),round(time.time()-begin,1),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
