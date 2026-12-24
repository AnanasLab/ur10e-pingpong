"""First recorded four-frame predictions on high trajectories in the fixed 70+70 run."""
from analyse import np,Path,rows
import sys
def main(prefix=""):
    data=[]
    for f in sorted(Path(prefix+'target25').glob('*.npz')):
        with np.load(f) as d:
            obs=d['obs'][:,0];tm=d['events'][:,0]
            for i,(s,e,h) in enumerate(zip(tm,tm[1:],d['h']),1):
                if h<.25:continue
                p=d['pred'];p=p[(p[:,0]>s)&(p[:,0]<e)&(abs(p[:,2]-s)<.055)]
                gap=np.diff(np.r_[s,obs[(obs>=s)&(obs<e)],e]).max()*1000
                data.append(dict(id=f.stem,arc=i,gap_ms=gap,error_ms=abs(p[0,3]-e)*1000 if len(p) else '',
                                 predicted_before_ms=(e-p[0,0])*1000 if len(p) else ''))
    rows(prefix+'arcs.csv',data)
    errors=[r['error_ms'] for r in data if r['error_ms']!='']
    print('arcs',len(errors),len(data),np.percentile(errors,[50,95]),np.median([r['gap_ms'] for r in data]))
if __name__=='__main__':main(*sys.argv[1:])
