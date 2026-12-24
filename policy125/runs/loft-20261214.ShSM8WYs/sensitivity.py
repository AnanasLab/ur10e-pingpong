"""Use the original 8 cm policy. Only the extra FIFO or initial velocities change."""
from series import *
from pose_select import select
from sensor import render_on
from collections import deque
from policy import Participant
class Lagged(Participant):
    def __init__(self,n):
        self.nlag=n
        super().__init__('physics',kp=.35,kv=.16,cal=float(np.loadtxt('cal_single.txt')))
    def reset(self):
        super().reset();self.fifo=None
    def policy(self,o):
        q,w=super().policy(o)
        if self.fifo is None:self.fifo=deque([(o['q'],.0285)]*self.nlag)
        self.fifo.append((q,w));return self.fifo.popleft()
if __name__=='__main__':
    select('high');rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    with Task(False,width=.0285) as t,open('stress.csv','w') as fp:
        wrap(t);render_on(t,('wrist',))
        out=csv.writer(fp);out.writerow(['delay_ticks','speed_scale','id','eligible','hits','stop','det','frames','blocked','pinched','seconds'])
        for lag,scale in [(0,1),(10,1),(0,2)]:
            p=Lagged(lag);nums=[]
            for i in range(1152,1176):
                row=rows[i].copy();row[7:9]*=scale
                log,a,b,pr=run(t,row,p,'rgb',10)
                nums.append(log[5])
                out.writerow([lag,scale,i,log[5]==10,log[5],log[6],log[8],log[9],log[11],log[12],log[7]])
                fp.flush()
            print('delay',lag*8,'vxvy',scale,nums,flush=True)
