from pathlib import Path
import shutil
base=Path('offline/ray_v1')
base.mkdir(exist_ok=True)
for name in ['engine.py','player150.py','real.py']:
 if not (base/('orig_'+name)).exists():shutil.copy(name,base/('orig_'+name))
shutil.copy('analysis/ballistic.py',base/'plate_ballistic.py')
shutil.copy('analysis/lag.json',base/'plate_lag.json')
p=(base/'orig_player150.py').read_text().replace('        if self.plan is None:return','        return self.encode(obs)\n\n    def encode(self,obs):\n        if self.plan is None:return')
(base/'player150.py').write_text(p)
p=(base/'orig_engine.py').read_text().replace('from fusion import Tracker,CAMS','''from fusion import Tracker,CAMS,view,ray
from pathlib import Path
from plate_ballistic import Ballistic
CAL=json.loads(Path(__file__).with_name('plate_lag.json').read_text())
BASE_LAG=np.array([.070,.0673,.0805])''').replace('self.track=Tracker()', '''self.track=Tracker()
        self.filter=Ballistic(BASE_LAG-np.array(CAL['lag_seconds']),FACE+source.shift)
        self.forecasts=[]
        self.first=None''')
a=p.index('        self.history.append')
b=p.index('        if t-self.lastpacket',a)
p=p[:a]+'''        for received,stamp,det in self.source.read(self.epoch+t):
            self.lastpacket=received-self.epoch
            # Reversal detection uses the original clock. Ray fit applies
            # the calibrated time offset once, as in the offline benchmark.
            ts=stamp-self.epoch-BASE_LAG
            if min(ts)<0 or not np.isfinite(det).all():continue
            arm=next((v for at,v in reversed(self.history) if at<=ts[0]),self.history[0][1])
            CAMS[0]['T']=cameras(ctrl.poses(arm))['wrist']
            hit=self.track.push(ts,det[:,4]<=0,det)
            if hit is not None:
                at,p,down=hit
                if not np.isfinite(p).all():continue
                self.points.append([at,*p,down])
                self.player.last=(at,p-self.filter.origin-[0,0,.020])
            rays=[]
            for j,box in enumerate(det):
                uv=view(j,box)
                if uv is not None:rays.append((ts[j],j,*ray(j,uv)))
            self.player.plan=self.filter.push(rays,hit)
            self.player.flight=self.filter.flight
            if self.first is None and self.filter.start is not None:
                first=min(self.points,key=lambda row:abs(row[0]-self.filter.start))
                self.first=np.array(first[1:4])-self.filter.origin-[0,0,.020]
    def decide(self,x,dq):
        c=self.controller;t=self.t-self.armed
        self.vision(x,t)
'''+p[b:]
p=p.replace('updates=messages','updates=[]').replace('self.player.update(obs)','self.player.encode(obs)').replace('first=a.frames[0][1]','first=self.first').replace('        y=forward(s,self.weights)', '''        _,v,stamp,cross,dest,incoming=a.plan
        self.forecasts.append([t,a.flight,stamp,cross,*dest,*v,incoming])
        y=forward(s,self.weights)''').replace('        if self.ready and self.t>=self.next','        if self.ready:self.history.append((self.t-self.armed,x.copy()))\n        if self.ready and self.t>=self.next').replace('points=run.points,neutral=neutral','points=run.points,neutral=neutral,forecasts=run.forecasts,lag_s=CAL["lag_seconds"]')
p=p.replace('        if s is None:return','''        if s is None:
            # A new rebound clears the previous fit. Do not lose the
            # existing ball-loss deadline while waiting for fresh rays.
            if self.calls and (a.last[1][2]<-.098 or t>self.forecasts[-1][3]+.19):
                self.reason='мяч ушёл'
            return''')
(base/'engine.py').write_text(p)
(base/'real.py').write_text((base/'orig_real.py').read_text().replace("Запускаю YOLO","Баллистический фильтр v1. Запускаю YOLO"))

