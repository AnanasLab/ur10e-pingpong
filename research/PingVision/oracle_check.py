"""Recompute the mask-only reference on CPU without the simulator or a GPU."""
from pathlib import Path
import numpy as np,json,csv
from pose import predict,errors,score,fit
a=np.load('ground.npz')
Y=a['Y'];s=a['part'];part=s=='test'
m=json.loads(Path('ideal.json').read_text())
aout=[]
for key,idx in [('0wrist',[0]),('0pair',[1,2]),('0triple',[0,1,2]),('1triple',[0,1,2])]:
    x=a['X'][:,int(key[0])][:,idx,:].reshape(len(s),-1)
    q,l=m[key]['settings']
    # Some accelerated BLAS builds leave stale FP status even for finite products.
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
        model=fit(x[s=='train'],Y[s=='train'],l,q)
    assert all(np.isfinite(a).all() for a in model.values())
    with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
        p=predict(x[part],model)
    assert np.isfinite(p).all()
    stats=score(Y[part],p)
    for k,v in m[key]['all'].items():assert abs(stats[k]-v)<.0001,(key,k,v,stats[k])
    print(key,stats)
    if key=='1triple':
        np.savez('oracle-only.npz',**model,views=idx,binary=True)
        deg,mm=errors(Y[part],p)
        with open('ideal.csv','w',newline='') as f:
            w=csv.writer(f)
            w.writerow('episode,black_up,true_a,true_b,du_mm,dv_mm,dn_mm,est_a,est_b,est_du,est_dv,est_dn,angle_error_deg,offset_error_mm'.split(','))
            w.writerows(np.c_[a['ids'][part],a['side'][part],Y[part],p,deg,mm])
