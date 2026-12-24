import real as r
from real import *
from unittest.mock import patch
from backends.stand.servo import register
from backends.stand.jog.motion import feedback
from engine import Rally
from contextlib import closing,nullcontext
import tempfile
class Frames:
    shift=SHIFT
    def __init__(self):self.maps=None
    def reset(self):self.epoch=time.monotonic()
    def read(self,t):return []
def test(q,images,width,expected):
    pos=register(width)
    src=Frames()
    with tempfile.TemporaryDirectory(dir="offline") as d:
        path=Path(d)
        with patch.object(r,'sample',lambda _: (np.ones(3)*time.monotonic(),images)):
            neutral,mount=locate(src,q,path)
        print('target deg',np.degrees(neutral))
        with closing(Rally(src,neutral,mount)) as run:
            x=feedback(q,pos);run.reset(x)
            for i in range(501):
                run.t=i*.008
                run.drive(x,run.controller.v[:6],(),deadline=None,publish=lambda *a,**kw:True)
                x=run.controller.x.copy()
                if run.ready:break
            print('ready',run.ready,run.t,run.reason)
            assert run.ready and not run.reason
    with patch.object(r.stand,'exclusive',return_value=nullcontext()),patch.object(r.stand,'opening',return_value=(pos,dict(q=q))),patch.object(r,'approach') as approach,patch.object(r,'cameras',return_value=nullcontext(src)),patch.object(r,'rally') as rally,patch.object(r,'sample',lambda _:(np.ones(3)*time.monotonic(),images)),patch.object(sys,'argv',['real.py','--real']),patch.object(sys.stdin,'isatty',return_value=True),patch.object(termios,'tcflush'),patch.object(sys.stdin,'fileno',return_value=0),patch('builtins.input',return_value=''),patch.object(Path,'mkdir'),patch.object(r,'locate',return_value=(neutral,mount)):
        r.main()
        assert not approach.called and rally.called
        print('no approach confirmed')
test(np.load('offline/now.npy'),[cv.imread(f'offline/now{i}.png')[:,:,::-1] for i in range(3)],.0391,True)
d=Path('logs/real-1797883033290722613')
test(np.load(d/'mount.npz')['q'],[cv.imread(str(d/f'grip{i}.png'))[:,:,::-1] for i in range(3)],.0391,True)
