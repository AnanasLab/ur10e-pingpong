"""Convert delivered detections to the policy input using the existing stereo estimator."""
import numpy as np
import torch as t
from camera import Cameras
from entry_gate import bootstrap

class Track:
    def __init__(self, *, short=False):
        self.short=short
        self.cam=Cameras('cpu')
        self.pending=[]
        self.packets=[]
        self.active=False
    def update(self,items,ts,transform=None):
        cam=self.cam
        transforms=cam.T[None,:,:3].clone()
        if transform is not None:
            transforms[0,0]=t.tensor(transform)
        for item in sorted(items,key=lambda a:a[1]):
            if not item[-1]:continue
            for other in sorted(self.pending,key=lambda a:abs(a[1]-item[1])):
                if item[0]==other[0] or abs(item[1]-other[1])>.0083334:continue
                uv=t.zeros(1,3,2);vis=t.zeros(1,3,dtype=t.bool);stamp=t.zeros(1,3)
                for j,tm,u,v,*rest in [item,other]:
                    uv[0,j]=t.tensor([u,v]);vis[0,j]=True;stamp[0,j]=tm
                p=cam.pair(uv,vis,transforms,stamp-.07,stamp)
                if p[0,4].isfinite():
                    self.pending.remove(other)
                    self.packets.append(p[0].clone())
                    break
            else:self.pending.append(item)
        self.pending=[a for a in self.pending if ts-a[1]<.04]
        self.packets=self.packets[-26:]
        h=t.zeros(1,26,5);h[:,:,4]=float('inf')
        if self.packets:h[0,:len(self.packets)]=t.stack(self.packets[::-1])
        data,launch,_=bootstrap(h,t.tensor([[ts]],dtype=t.float32),t.tensor([[self.active]]),'up',
                                  min_eta=0. if self.active and self.short else None)
        if launch.item():
            self.active=True
            self.packets=[a for a in h[0].flip(0) if a[4].isfinite()]
        ok,p,v,xy,eta,age,_=data
        if not self.active:return None
        return t.cat([p,v,xy,eta,age,ok.float()],1)[0].tolist()

if __name__=='__main__':
    import json
    from pathlib import Path
    t.set_num_threads(1)
    rows=[json.loads(l) for l in open('../PingShadow/shadow.jsonl')]
    trials=[]
    for m in json.load(open('../PingShadow/metrics.json')):
        start=m['first']['time']-.6
        tr=Track();seq=[]
        for r in rows:
            if not start<=r['t']<start+1.25:continue
            track=tr.update(r['items'],r['t'])
            if track is None:continue
            if not seq:
                assert r['launch']
                origin=r['t']
            if 'cmd' not in r:break
            seq.append(dict(t=r['t']-origin,track=track))
        assert len(seq)>=12
        trials.append(seq)
    Path('trials.json').write_text(json.dumps(trials))
    print([len(s) for s in trials])


class RallyTrack:
    """One passive first contact, then fit each new flight without old exposures."""
    def __init__(self, *, short=True):
        self.tracker = Track(short=short)
        self.cut = -float("inf")
        self.contact = None
        self.flight = 0

    def update(self, items, now, wrist=None):
        if self.contact is not None and now >= self.contact:
            self.cut = self.contact
            self.contact = None
            self.tracker.pending.clear()
            self.tracker.packets.clear()
        items = [d for d in items if d[1] - .070 >= self.cut]
        track = self.tracker.update(items, now, wrist)
        if track is None:
            return None
        if not track[10] or track[9] > .16:
            return [0.] * 11
        if self.contact is None:
            # Position and velocity are forecasts 70 ms ahead. Require an ascent
            # at the latest exposure to begin a new flight after a predicted hit.
            if track[5] + 9.81 * (track[9] + .070) <= 0:
                return [0.] * 11
            self.flight += 1
        self.contact = now + track[8]
        return track
