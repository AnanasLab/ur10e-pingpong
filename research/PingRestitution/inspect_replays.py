from pathlib import Path
import sys,json
import numpy as np
def show(folder):
    for p in sorted(folder.glob('*.npz')):
        a=np.load(p)
        count=a['count']
        heights=a['peaks']*100
        c=a['contacts']
        print(p.stem, 'ge10',int((count>=10).sum()),'stable',int((a['band']>=5).sum()),'ge5',int((count>=5).sum()))
        def vals(v):
            return ' '.join(f'{np.median(q[np.isfinite(q)]):4.1f}' if np.isfinite(q).any() else '   -' for q in v.T)
        print('  peaks',vals(heights),'\n  mms  ',vals(c[:,1:,1]*1000))
        if p.stem=='matched':
            e=a['central']
            for lo,hi in zip([.579,.65,.7,.75,.8],[.65,.7,.75,.8,.901]):
                m=(e>=lo)&(e<hi)
                print(' ',lo,'n',int(m.sum()),'ge10',int(sum(count[m]>=10)),'stable',int(sum(a['band'][m]>=5)),'peaks',vals(heights[m]))
if __name__=='__main__':show(Path(sys.argv[1]))
