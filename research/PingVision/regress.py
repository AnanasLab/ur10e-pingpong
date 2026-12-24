"""Ridge on binary/soft mask descriptors, hyperparameters on independent val only."""
import os,sys,json
from pathlib import Path
import numpy as np
from pose import optimize,score,predict,errors
def run(folder):
    d=dict(np.load(folder/'features.npz'))
    part=d['part'];Y=d['Y'];X=d['X'];ids=d['ids']
    tr=(part=='train')|(part=='calib')
    va=part=='val'
    out={};preds={}
    for views,tag in [([0],'wrist'),([1,2],'pair'),([0,1,2],'triple')]:
        for mode in [0,1]:
            key=tag+('Hard','Soft')[mode]
            x=X[:,views,mode,:].reshape(len(Y),-1)
            m,p=optimize(x,Y,tr,va)
            y=predict(x,m);preds[key]=y
            np.savez(folder/(key+'.npz'),views=views,binary=not bool(mode),**m)
            out[key]=dict(config=p)
            for name in ('val','test','stress'):
                which=part==name
                if not which.any():continue
                out[key][name]=score(Y[which],y[which])
                for j in [0,1]:
                    ix=which&(d['side']==j)
                    out[key][name+('Red','Black')[j]]=score(Y[ix],y[ix])
                ix=which&(np.linalg.norm(Y[:,:2],axis=1)>.001)
                out[key][name+'Tilt']=score(Y[ix],y[ix])
            a=out[key]['val']
            print(key,p,'val',a['valid'],round(a['p50'],4),round(a['p90'],4),a['le05'],round(a['mm50'],3),flush=True)
    def criterion(key):
        v=out[key]['val']
        return v['mae_deg']+0.15*v['mm50']+4*(1-v['valid']/v['n'])
    best=min(out,key=criterion)
    print('selected',best,out[best].get('test',{}),flush=True)
    (folder/'pose.npz').write_bytes((folder/(best+'.npz')).read_bytes())
    np.savez(folder/'estimates.npz',ids=ids,Y=Y,part=part,side=d['side'],selected=preds[best],**preds)
    (folder/'models.json').write_text(json.dumps(dict(selected=best,stats=out),indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
