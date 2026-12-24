import numpy as np,json
from pathlib import Path
from model import blade,poses,Q
from adapter import feedback
from scipy.interpolate import interp1d
from review import rays
here=Path(__file__).resolve().parent
paths=sorted((here/'raw').glob('vision.*'),key=lambda p:float((p/'armed.json').read_text()))
class Run:
    def __init__(self,path):
        self.path=path
        self.start=float((path/'armed.json').read_text())
        motion=json.loads((path/'motion.json').read_text())
        self.log=log=motion['log']
        self.rows=[json.loads(line) for line in (path/'shadow.jsonl').read_text().splitlines()]
        self.t=t=np.array([r['t']-log[0]['t'] for r in log])
        self.vt=np.array([r['time']-self.start for r in self.rows])
        self.ft=np.array([r['flight'] for r in self.rows])
        self.track=np.array([r['track'] or np.zeros(11) for r in self.rows])
        self.packets=np.array([[j,stamp+r['start']-self.start,u,v,c,pc,valid] for r in self.rows for j,stamp,u,v,c,pc,valid in r['items']])
        self.dets=[self.packets[(self.packets[:,0]==j)&(self.packets[:,-1]>0)] for j in range(3)]
        self.ts=[arr[:,1] for arr in self.dets]
        b=[blade(poses(feedback(r['q'],181))) for r in log]
        self.p=np.array([p for p,R,J in b])
        self.n=np.array([-R[:,1] for p,R,J in b])
        self.v=np.array([J@np.array(r['dq']) for (_,_,J),r in zip(b,log)])
        self.cmd=np.array([r['command'] or np.zeros(5) for r in log])
        self.time=lambda mat:interp1d(t,mat,axis=0,bounds_error=False,fill_value=(mat[0],mat[-1]))
        self.pose,self.vel,self.norm=map(self.time,[self.p,self.v,self.n])
        self.pred={}
        for j in range(1,self.ft.max()+1):
            ix=(self.ft==j)&(self.track[:,10]>0)
            self.pred[j]=self.vt[ix]+self.track[ix,8]
        self.ack={r['seq'] for r in log}<={row[3] for row in motion['rtde']}
if __name__=='__main__':
 for path in paths:
    r=Run(path)
    print('\n',path.name,r.ack,round(r.t[-1],3),round(r.vt[-1],3))
    for j,d in enumerate(r.dets):
        print(j,len(d),' '.join('%.2f-%.2f'%(a[0,1],a[-1,1]) for a in np.split(d,np.flatnonzero(np.diff(d[:,1])>.15)+1) if len(a)>1))
    if not r.pred:continue
    for j,p in r.pred.items():
        ix=(r.ft==j)&(r.track[:,10]>0)
        print(j,len(p),'start %.3f'%r.vt[ix][0], 'eta',p[[0,-1]].round(3), 'xy', (1000*r.track[ix][-1,6:8]).round(1),'q',(1000*r.pose(p[-1])).round(1),'v',(r.vel(p[-1])[:3]*1000).round(1))
    for j in [1,2]:
        d=r.dets[j];d=d[d[:,1]>r.pred[1][0]-.92]
        print(j,' '.join('%.3f=%d'%(a[1],a[3]) for a in d[::3]))
