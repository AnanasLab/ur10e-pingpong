from pathlib import Path
src=Path('candidate.py').read_text().replace('class Rally:',"""from fusion import Tracker as RawTracker

class Tracker(RawTracker):
    # Reject incoherent 3D samples before they feed the velocity estimate.
    def __init__(self):
        super().__init__()
        self.outliers=0

    def push(self,ts,miss,boxes):
        falling=self.fall
        hit=super().push(ts,miss,boxes)
        if hit is None:return
        t,p,_=hit
        # XY stays slow even at a vertical reversal. Allow a full ball diameter
        # for triangulation error plus 1.5 m/s laterally and 4 m/s vertically.
        for at,prev in reversed(self.history[-5:-1]):
            dt=t-at
            if dt>.085:break
            d=p-prev
            if d[0]**2+d[1]**2>(.040+1.5*dt)**2 or abs(d[2])>.040+4*dt:
                self.history.pop()
                self.fall=falling
                self.outliers+=1
                return
        return hit


class Rally:""").replace('size_rejections=run.side.size','xyz_rejections=run.track.outliers,size_rejections=run.side.size')
Path('robust.py').write_text(src)
