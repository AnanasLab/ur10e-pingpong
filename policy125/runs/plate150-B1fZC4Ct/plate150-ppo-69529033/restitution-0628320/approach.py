from pathlib import Path
import numpy as np,json
import test as t
from multiprocessing import Pool
root=Path(__file__).parent
class Profile(t.Bench):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.pre=[]
    def advance(self):
        if self.impacts and len(t.record)<2:
            dt=self.d.time-self.base
            if dt>self.cfg['delay']:
                rel=self.R.T@(self.ball.qpos[:3]-self.racket.qpos[:3])
                self.pre.append((dt,self.R[:,2]@self.racket.qvel[:3],self.racket.qvel[3:].copy(),self.control.v[:6].copy(),self.v.copy(),self.control.x[:6].copy(),rel))
        return super().advance()
    def close(self):
        global trial
        trial={}
        if len(t.record)>=2:
            c=t.record[1]
            pre=[x for x in self.pre if x[0]>t.record[0]['time']+.04 and x[0]<c['time']]
            if len(pre)>1:
                time,vnormal,omega,vref,vjoint,qref,rel=map(np.asarray,zip(*pre))
                time-=c['time']
                loc=rel[-1]
                curve=vnormal+omega[:,0]*loc[1]-omega[:,1]*loc[0]
                cap=t.w.ctrl.ACC[:6]
                rat=np.abs(np.diff(vref,axis=0))/(.008*cap)
                trial=dict(e=c['e'],v=c['p_vn'],need=c['need'],rel=loc.tolist(),peak=max(max(curve),c['p_vn']),tpeak=time[np.argmax(curve)] if max(curve)>c['p_vn'] else 0.,p150=max(curve[time>=-.150].max(),c['p_vn']),any_full=float(np.mean(rat.max(1)>.999)),j45_full=float(np.mean(rat[:,3:5].max(1)>.999)),qdot=np.max(abs(vjoint),0).tolist(),saturated=self.sat,pre=c['in_vz'],post=c.get('vz_out'))
        super().close()
def run(seed):
    x=t.run(('tiny','floor85',seed))
    return dict(seed=seed,heights=x['heights'],hits=x['hits'],**trial)
if __name__=='__main__':
    t.weights={'tiny':t.snapshot()}
    t.w.field=t.field;t.r.Bench=Profile
    with Pool(7) as pool:out=pool.map(run,range(80000,80040))
    ref=list(map(json.loads,(root/'tiny-floor85-40.jsonl').read_text().splitlines()))
    print('identical',sum(x['heights']==y['heights'] for x,y in zip(out,ref)))
    (root/'approach.json').write_text(json.dumps(out))
    a=[x for x in out if 'peak' in x]
    print('n',len(a))
    for k in ['v','peak','p150','tpeak','need','any_full','j45_full','qdot','saturated','pre','post']:
        print(k,np.percentile([x[k] for x in a],[10,50,90],axis=0).round(4).tolist())
    print('counts => above required peak, actual',*[sum(x[k]>=x['need'] for x in a) for k in ['peak','v']])
    print('counts >.2 m/s peak, actual',*[sum(x[k]>=.2 for x in a) for k in ['peak','v']])
    print('steady speed at 30cm drag=.112')
    for e in [.8,.83,.85,.9]:
        g=9.81;k=.112;h=.30
        up=np.sqrt(g*np.expm1(2*k*h)/k)
        down=np.sqrt(-g*np.expm1(-2*k*h)/k)
        print(e,up,down,(up-e*down)/(1+e))

