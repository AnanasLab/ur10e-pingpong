"""CPU-only counterfactuals, no connection to the stand or any command API."""
import torch as t,sys,os,json
import numpy as np
from pathlib import Path
import sim_arm
sys.modules['arm']=sim_arm
import fast,stroke,probe,warm,paired
import camera
t.set_num_threads(2)
# speed multiplier, vertical slew, generator envelope, joint accel, feedforward, constant lag, idealized pixel pair timing
cases={
 'base':(1,1,1,1,.90,False,False),
 'speed':(1.5,1,1,1,.90,False,False),
 'joint':(1,1,1,1.5,.90,False,False),
 'rise':(1,1.5,1,1,.90,False,False),
 'slope':(1,1,1.5,1,.90,False,False),
 'swing':(1,1.5,1.5,1,.90,False,False),
 'combined':(1.5,1.5,1.5,1.5,.90,False,False),
 'lag':(1,1,1,1,.90,True,False),
 'vision':(1,1,1,1,.90,False,True),
 'nominal':(1,1,1,1,.73,False,False),
 'swing73':(1,1.5,1.5,1,.73,False,False),
 'combined73':(1.5,1.5,1.5,1.5,.73,False,False),
 'rise73':(1,1.5,1,1,.73,False,False),
 'moderate':(1.25,1.25,1.25,1,.78,False,False),
 'mid':(1.5,1.5,1.5,1,.78,False,False),
 'mid_joint':(1.5,1.5,1.5,1.5,.78,False,False),
}
native_pair=camera.Cameras.pair
def early_pair(self,uv,vis,T,ts,delivery):
    return native_pair(self,uv,vis,T,ts,ts+.01)
def configure(params):
    s,rise,slope,j,e,lag,vision=params
    stroke.configure(6,True,e=e)
    stroke.CAP=.37*s
    stroke.RISE=3.2*rise
    stroke.SLOPE=.8*slope
    sim_arm.TCP_CAP=.4*s
    sim_arm.JOINT_CAP=.75*s
    sim_arm.JOINT_ACCEL_SCALE=j
    sim_arm.CMD_CONSTANT=lag
    camera.Cameras.pair=early_pair if vision else native_pair
def run(label,weights,ec,only):
    folder=Path('limits')/label;folder.mkdir(parents=True,exist_ok=True)
    results={}
    for name in only or cases:
        args=cases[name]
        configure(args)
        fp=folder/name
        if not fp.with_suffix('.npz').exists():
            warm.trial(z=np.random.default_rng(7601).uniform(.44,.5,400),seed=1,weights=weights,coeff=ec,edge=False,log=str(fp),inspect=True)
        a=np.load(fp.with_suffix('.npz'))
        c=a['contacts'][:,1:6]
        med=lambda x:round(float(np.nanmedian(x)),4) if np.isfinite(x).any() else None
        q=dict(params=args,ge10=int(sum(a['count']>=10)),stable=int(sum(a['band']>=5)),ge5=int(sum(a['count']>=5)),speed=med(c[:,:,1]),h10=med(a['peaks'][:,9]*100),h5=med(a['peaks'][:,4]*100))
        results[name]=q
        print('TEST',name,*list(q.values())[1:],flush=True)
        (folder/'stats.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],float(sys.argv[3]),sys.argv[4:])
