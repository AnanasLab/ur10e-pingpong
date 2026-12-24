from bench import *
from sensor import render_on,wrist,cv
def record(folder='pilot',first=0,count=4,height=.30,number=20,view='high',kp=.23,kv=.115):
    rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    select(view);root=Path(folder);root.mkdir(exist_ok=True)
    start=time.monotonic()
    with Task(False,width=.0285) as t:
        wrap(t);render_on(t,('wrist',))
        for j in range(first,first+count):
            key=root/str(j)
            if j==first:
                key.mkdir(exist_ok=True)
                def frame(stamp,q,rgb):
                    img=wrist(rgb['wrist']);cv.imwrite(str(key/f'{stamp:04d}.webp'),img[:,:,::-1],[cv.IMWRITE_WEBP_QUALITY,79])
                t.e.on_frame=frame
            else:t.e.on_frame=None
            p=Loft(height=height,kp=kp,kv=kv)
            r=trial(t,rows[j],p,number,'rgb')
            np.savez_compressed(str(key)+'.npz',**r)
            print(j,r['stop'],len(r['events']),np.round(r['h']*100).astype(int),r['accepted'],r['seen'],'offset',round(r['offset'].max()*1e3),'sec',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':record(*[t(v) for t,v in zip([str,int,int,float,int,str,float,float],sys.argv[1:])])
