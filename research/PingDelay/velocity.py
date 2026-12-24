"""Estimate errors on the first recorded prediction of each high arc. Truth is used after the run."""
from analyse import rows,Path,np
def main():
    err=[];samples=[];total=0
    for f in sorted(Path('sweep/random').glob('*.npz')):
        with np.load(f) as d:
            a=d['a'];ob=d['obs'];logs=d['logs'];t=d['events'][:,0]
            ref=np.stack([np.interp(ob[:,0],a[:,0],a[:,k]) for k in (1,2,3)],1)
            err.extend(abs(ref-ob[:,1:4])*1000)
            for j,(s,u) in enumerate(zip(t,t[1:])):
                if d['h'][j]<.25:continue
                total+=1
                p=d['pred'];p=p[(p[:,0]>s)&(p[:,0]<u)&(abs(p[:,2]-s)<.055)]
                if not len(p):continue
                r=p[0];l=logs[np.argmin(abs(logs[:,0]-r[0]))];k=np.searchsorted(a[:,0],r[1])
                vx,vy=abs(l[7:9]-a[k,4:6])*1000
                samples.append(dict(id=int(f.stem),arc=j+1,return_error_ms=abs(r[3]-u)*1000,
                    vx_error_mm_s=vx,vy_error_mm_s=vy,remaining_s=u-r[1],y_if_held_mm=vy*(u-r[1])))
    rows('sweep/velocity.csv',samples)
    print('N high',total,'N predicted',len(samples),'observations',len(err),'p50,p95',np.percentile(err,[50,95],axis=0))
    for key in list(samples[0])[2:]:print(key,np.percentile([s[key] for s in samples],[50,95]))
if __name__=='__main__':main()
