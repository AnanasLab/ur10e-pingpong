import sys
sys.path.insert(0,'vision49_live')
import engine as old
import candidate as new
from types import SimpleNamespace
from collections import deque
import numpy as np,csv,time
from pathlib import Path
from plate import SHIFT,FACE,Q,WIDTH,ctrl
jaw=ctrl.target(Q,WIDTH)[6]
class Feed:
 def read(self,t):
  while self.i<len(self.rows) and self.rows[self.i,0]<=t:
   a=self.rows[self.i];self.i+=1
   yield a[0],a[1:4],a[4:].reshape(3,5)
def replay(module):
 r=module.Rally.__new__(module.Rally)
 r.source=Feed();r.source.rows=rows;r.source.i=0;r.epoch=0.
 r.wall_rejections=0;r.side=new.SideDetections();r.history=deque(maxlen=80);r.points=[];r.first=None
 r.track=module.Tracker();r.player=SimpleNamespace()
 r.filter=module.Ballistic(module.BASE_LAG-np.array(module.CAL['relative_lag_s']),FACE+SHIFT)
 result=[]
 for k,tm in enumerate(times):
  if tm<0:continue
  x=np.r_[s[k,3:9],jaw];r.history.append((tm,x))
  if k and s[k,1]==s[k-1,1] and s[k,1]>0:continue
  if k and s[k,1]==0 and k%2:continue
  r.vision(x,tm)
  if r.filter.plan is not None:
   pos,v,stamp,cross,dest,incoming=r.filter.plan
   result.append([tm,r.filter.flight,stamp,cross,*dest,*v,incoming])
 return np.asarray(result).reshape(-1,10),r
out=Path(__file__).parent
hits=np.genfromtxt(out/'hits.csv',delimiter=',',skip_header=1)
with open(out/'summary.csv','w') as stream,open(out/'errors.csv','w') as errors:
 report=csv.writer(stream);err=csv.writer(errors)
 report.writerow('run packets corner jumps replay flights_before flights_after changes isolated'.split())
 err.writerow('run hit lead_ms old_dx_mm old_dy_mm new_dx_mm new_dy_mm'.split())
 for d in sorted(Path('logs').glob('real-*')):
  if not (d/'detections.bin').exists():continue
  raw=np.fromfile(d/'detections.bin').reshape(-1,19)
  if not len(raw):continue
  check=new.SideDetections()
  for row in raw:check.clean(row[1:4],row[4:].reshape(3,5))
  prefix=[d.name,len(raw),check.corner,check.jumps]
  if not (d/'epoch.txt').exists() or not (d/'rally.npz').exists():
   report.writerow(prefix+['boxes']);continue
  a=np.load(d/'rally.npz');s=a['steps'];fc=a.get('forecasts',[])
  rows=raw.copy();rows[:,:4]-=float((d/'epoch.txt').read_text());rows=rows[rows[:,0]>=0]
  if not len(s) or not len(rows):report.writerow(prefix+['boxes']);continue
  times=s[:,0]-(s[np.where(s[:,1]>0)[0][0],0]-fc[0,0] if len(fc) else 1.36)
  b,rb=replay(old);c,rc=replay(new)
  changed=len(b)!=len(c) or not np.array_equal(b,c)
  report.writerow(prefix+['vision' if len(fc) else 'approx',rb.filter.flight,rc.filter.flight,int(changed),rc.side.isolated])
  stream.flush()
  label=int(d.name[11:15])
  if changed:print('DIFF',label,rb.filter.flight,rc.filter.flight,rc.side.corner,rc.side.jumps,rc.side.isolated,flush=True)
  if d.name.startswith('real-179795'):
   for h in hits[hits[:,0]==label]:
    at=h[3]
    for lead in [.20,.15,.10,.05]:
     result=[]
     for arr in [b,c]:
      ok=arr[(arr[:,1]==h[2])&(arr[:,0]<=at-lead)]
      if not len(ok):result.extend([np.nan]*2);continue
      f=ok[-1];result.extend(np.round((f[4:6]+f[6:8]*(at-f[3]))*1000-h[4:6],3))
     err.writerow([label,int(h[2]),round(lead*1000),*result])
  if label==4392:
   for arr in [b,c]:
    print('4392',np.rint(arr[(abs(arr[:,0]-74.1476)<.06),4]*1000),flush=True)
print('DONE')
