"""Local camera/servo transport. All timestamps use the Linux host monotonic clock."""
import os, json, time
from pathlib import Path
import numpy as np

def publish(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False))
    os.replace(tmp,path)

class Live:
    """Arm only after the executor owns this session. Consume at most one ascent."""
    def __init__(self,directory):
        self.root=Path(directory)
        self.first=None
        self.last=-1
        self.armed=None
        self.deadline=None
        self.poses=[]
    def __call__(self,r,age):
        from model import cfg,ZERO
        from sorbonne_control.control import poses
        from jog.motion import feedback
        now=time.monotonic()
        if self.armed is None:
            self.armed=now
            publish(self.root/'armed.json',now)
        if self.first is not None and now-self.first>.5:return None
        if age>35:return None
        self.poses.append((now,r['q'].copy()))
        self.poses=self.poses[-14:]
        q=min(self.poses,key=lambda x:abs(now-.07-x[0]))[1]
        tcp=poses(feedback(q,175))['tcp'].copy()
        tcp[:3,3]-=tcp[:3,:3]@np.array(cfg['links'][8])[:3,3]+ZERO
        wrist=tcp@np.asarray(cfg['wrist'])
        publish(self.root/'pose.json',wrist[:3].tolist())
        path=self.root/'packet.json'
        if not path.exists():
            if now-self.armed>.25:raise TimeoutError('No camera heartbeat')
            return False
        data=json.loads(path.read_bytes())
        ts=data['time']
        if not 0<=now-ts<=.045:
            if -.003<now-ts<0:return False
            raise TimeoutError('Stale camera stream')
        if self.deadline is not None and now>=self.deadline:return None
        if ts==self.last or ts<self.armed:return False
        if ts<self.last:raise RuntimeError('Non-monotonic data')
        self.last=ts
        track=data['track']
        if track is None:
            if self.first is not None:return None
            return False
        if self.first is None:
            if not track[10] or track[8]<.10:return None
            self.first=ts
        if track[10]:
            if track[9]>.16:return None
            self.deadline=min(self.first+.5,ts+track[8])
        elif self.deadline is None or ts-self.first>.5:return None
        return ts-self.first,track
