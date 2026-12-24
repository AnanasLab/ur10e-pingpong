from jog.motion import Planner,feedback,poses
import numpy as np,json
from pathlib import Path
cfg=json.loads(Path(__file__).with_name('arm.json').read_text())
home=np.array([ 1.28998768, -1.66520085,  1.69343597, -1.59341588, -1.56306726,-0.31848413])
goal=np.array(cfg['q'])
def report(p,way,pos=3):
    for j,q in enumerate(way):
        x=feedback(q,pos)
        r=p.measure(x)
        print(np.round(r['q'],2), 'tcp',np.round(r['tcp'],1),'width',round(r['width'],1),'min',[(m,round(r[m]['mm'],2),r[m]['link'],r[m]['part']) for m in ['stand','tool','own']])
        if j>0:
            a=feedback(way[j-1],pos)
            print('path',p.g.path(a,x), 'min distance',np.round(np.min([p.g.inspect(xx,.25) for xx in np.linspace(a,x,81)],0)*1000,2))
if __name__=='__main__':
    p=Planner()
    report(p,[home,goal])
    print(poses(feedback(goal,3))['tool0'])
    p.close()
