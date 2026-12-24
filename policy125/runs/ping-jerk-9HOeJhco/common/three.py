"""Three calibrated views, independent transport jitter and time-matched exposures."""
import sys
import numpy as np,cv2 as cv
from exact import Task,wrap,render_on,trial,SubstepDriver,Path
from stereo import Fusion
from design import release,schedules,SEED
from rig import configure,NAMES
from channel import Channel,jitter
from sorbonne_control.station import DELAYS
def side_schedule(i,j):
    # Use each D455 at 15 Hz with a random initial phase and staggered by two wrist frames.
    phase=(int(np.random.default_rng([SEED,i,55]).integers(4))+2*(j-1))%4
    key=NAMES[j]
    center=np.random.default_rng([SEED,i,66,j]).uniform(-15,15)+1000*DELAYS[key]
    return phase,jitter(center,25,[SEED,i,77,j])
class ThreeLine(SubstepDriver):
    def start(self,idx,folder=None):
        self.phases={};self.side_lines={}
        for j,key in enumerate(NAMES[1:],1):
            self.phases[key],delay=side_schedule(idx,j)
            self.side_lines[key]=Channel(delay)
        camera,command,cam,cmd=schedules(idx,'random')
        self.begin(Fusion(8,.006),folder,camera,command,batch=True)
        return [25,cam,cmd,70,25,8]
    def sides_capture(self,images,ms,index):
        for k,phase in self.phases.items():
            if index%4==phase:
                self.side_lines[k].put(ms,images[k])
                if self.save is not None:
                    name=self.save/f'{k}-{ms:05}.webp'
                    assert cv.imwrite(str(name),cv.resize(images[k],(640,400),interpolation=cv.INTER_AREA)[:,:,::-1],[cv.IMWRITE_WEBP_QUALITY,86])
    def finish(self,res):
        res=super().finish(res)
        for k in self.side_lines:res[k]=np.array(self.side_lines[k].history)
        res['matched']=np.array(self.player.rays).reshape(-1,10)
        res['fits']=np.array(self.player.fits).reshape(-1,5)
        return res

def run(first,count,root='three',save=True):
    root=Path(root);root.mkdir(exist_ok=True)
    configure()
    with Task(False,width=.0285,d=25) as task:
        wrap(task);render_on(task,NAMES)
        timer=ThreeLine(task)
        for i in range(first,first+count):
            folder=root/'frames' if i==0 and save else None
            if folder:folder.mkdir(exist_ok=True)
            settings=timer.start(i,folder)
            r=timer.finish(trial(task,release(i),timer,20,'rgb'))
            np.savez_compressed(root/f'{i}.npz',**r,trial_id=i,initial=release(i),settings=settings,mode='new',local=False,rest=False,batch=True,condition='random')
            print(i,r['stop'],len(r['events']),int(len(r['h'])==19 and np.all(abs(r['h'][-5:]-.30)<=.05)),r['accepted'],np.sum(r['a'][:,28]),'matched',*[sum(r['matched'][:,2]==j) for j in [1,2]],'minZ',round(r['a'][:,9].min(),3),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
