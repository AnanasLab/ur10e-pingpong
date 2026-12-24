"""Fit static grasp regressors to predictions, never to test frames."""
from pathlib import Path
import json,sys
import numpy as np,cv2 as cv
from concurrent.futures import ThreadPoolExecutor
from vision import Reader,decode,WINDOWS,infer_pose
from evaluate import get
from pose import score,fit,predict,optimize,feature,target
import torch
def infer(folder,model):
    rows=[json.loads(s) for f in sorted(Path().glob('variant-?.jsonl')) for s in f.read_text().splitlines()]
    assert len(rows)==3524
    data=[]
    with ThreadPoolExecutor(5) as pool:
        for k in range(0,len(rows),20):
            batch=rows[k:k+20]
            sets=list(pool.map(get,batch))
            boxes,logits=model.batch([im for ins,m in sets for im in ins])
            for j,r in enumerate(batch):
                features=[]
                for v in range(3):
                    a=3*j+v; s=WINDOWS[v][2]
                    prob=decode(logits[a,1],boxes[a,1],s) if boxes[a,1,4]>=.25 else np.zeros((s,s))
                    features.append([feature(prob>.5,WINDOWS[v][:2]),feature(prob,WINDOWS[v][:2])])
                data.append(features)
    np.savez_compressed(folder/'shapes.npz',X=np.array(data),Y=np.stack([target(r['grip']) for r in rows]),part=[r['split'] for r in rows],ids=[r['id'] for r in rows],side=[r['side'] for r in rows])
def run(folder):
    d=[dict(np.load(folder/(name+'.npz'))) for name in ['features','shapes']]
    x,y,s,ids=[np.concatenate([v[name] for v in d]) for name in ('X','Y','part','ids')]
    tr=np.isin(s,['train','calib','shape_fit']);va=np.isin(s,['val','shape_val'])
    assert not set(ids[tr])&set(ids[~tr])
    scores={};preds={};best=np.inf;select=None
    for key in ['normal','binary','soft']:
        if key=='normal':m=dict(np.load(folder/'pose.npz'))
        else:
            a=x[:,:,0 if key=='binary' else 1,:].reshape(len(y),-1)
            m,param=optimize(a,y,tr,va)
            m.update(views=np.arange(3),binary=key=='binary')
            np.savez(folder/(key+'Plus.npz'),**m)
        a=x[:,m['views'],0 if m['binary'] else 1,:].reshape(len(y),-1)
        pred=predict(a,m);preds[key]=pred
        scores[key]={}
        for nm in ('val','shape_val','test','stress','geometry4','geometry5','geometry6','geometry7'):
            ix=s==nm
            scores[key][nm]=score(y[ix],pred[ix])
        cost=np.mean([v['mae_deg']+.05*v['mm50']+5*(1-v['valid']/v['n']) for v in [scores[key]['val'],scores[key]['shape_val']]])
        if cost<best:best=cost;select=key
        print(key,round(cost,4),[(nm,round(v['p50'],3),round(v['p90'],3),v['le05']) for nm,v in scores[key].items()],flush=True)
    print('selected',select)
    candidate='pose.npz' if select=='normal' else select+'Plus.npz'
    Path('pose.npz').write_bytes((folder/candidate).read_bytes())
    np.savez_compressed(folder/'all.npz',ids=ids,Y=y,part=s,side=np.concatenate([v['side'] for v in d]),selected=preds[select],**preds)
    (folder/'geometry.json').write_text(json.dumps(dict(selected=select,scores=scores),indent=2))
if __name__=='__main__':
    torch.set_num_threads(2)
    folder=Path('eval')
    if '--fit' not in sys.argv:infer(folder,Reader('vision.pt','cuda'))
    run(folder)
