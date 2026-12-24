"""Fit one constant range correction from the six still frames in sensor.check()."""
from series import *
from pixels import detect,cv
from policy import directions
if __name__=='__main__':
    with Task(False,width=.0285) as t:
        a=rollout(t,[0,0,.106],np.zeros(6),1.45,60)
        vals=[]
        for path in sorted(Path('check').glob('wrist*.png')):
            j=int(path.stem[5:]);T=directions(a[j,13:19])[0]
            vals.append(np.linalg.norm(a[j,1:4]+P-T[:3,3])-detect(cv.imread(str(path))[:,:,::-1])[3])
        assert len(vals)==6 and np.isfinite(vals).all()
        np.savetxt('cal_single.txt',[np.median(vals)])
        print('one drop, constant correction in mm',np.median(vals)*1e3)
