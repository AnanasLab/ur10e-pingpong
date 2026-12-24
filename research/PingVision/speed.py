"""Matched camera crops, confidence, top-one and edge policy. Times exclude exposure and queues."""
from pathlib import Path
from evaluate import *
import statistics
import hashlib
def metric(model,images,detector):
    # Use the input resolution at which each model trained.
    if detector:
        b,_=model.batch(images)
        return b[:,0]
    a=np.stack([cv.resize(im,(320,320),interpolation=cv.INTER_LINEAR) for im in images])
    x=torch.from_numpy(a).cuda().permute(0,3,1,2).half()/255.
    out=model(x)[0].transpose(1,2)
    pick=out[torch.arange(len(a),device=x.device),out[:,:,4].argmax(1)].float().cpu().numpy()
    pick[:,:4]*=np.array([len(im)/320 for im in images])[:,None]
    return pick
def view(row,det):
    x,y,s=row[:3];u,v,w,h,c=det
    return [x+u-.5,y+v-.5,float(c),int(min(u-w/2,v-h/2,s-u-w/2,s-v-h/2)<1.5)]
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    from ultralytics import YOLO
    from metrics import estimate
    from vision import infer_pose
    from pose import predict
    rows=[r for r in records() if r['split'] in ('test','stress','arcs')]
    d=dict(np.load('eval/results.npz'))
    good=np.isin(d['part'],['test','stress','arcs'])
    d={k:v[good] for k,v in d.items()}
    assert np.array_equal(d['ids'],[r['id'] for r in rows])
    rgb,gt=get(rows[0])
    out={}
    for v in ['ball_init.pt','vision.pt']:
        isnew=v=='vision.pt'
        model=Reader(v,'cuda') if isnew else YOLO(v).model.eval().to('cuda').fuse(verbose=False).half()
        times=[]
        for it in range(132):
            t0=time.perf_counter()
            metric(model,rgb,isnew)
            if it>=12:times.append((time.perf_counter()-t0)*1000)
        out[v]=dict(p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))
        print(v,out[v],flush=True)
        if isnew:
            # Check that the shipped one-shot API matches the batch scoring on the same three crops.
            keys=['wrist','left','right'];frames={}
            for j,(x,y,s) in enumerate(WINDOWS):
                fr=np.zeros((240,424,3) if j==0 else (480,640,3),dtype='uint8')
                fr[y:y+s,x:x+s]=rgb[j];frames[keys[j]]=0.,fr
            pred=model.read(frames)
            p=infer_pose([pred[k]['mask'] for k in keys])
            y=np.load('eval/all.npz');ie=np.flatnonzero((y['ids']==rows[0]['id'])&(y['part']=='test'))[0]
            assert p is not None
            vec=np.r_[p['tilt_components_deg'],p['offset_mm']]
            diff=np.abs(vec-y['selected'][ie])
            print('api',rows[0]['key'],vec,diff,flush=True)
            out['api']=dict(key=rows[0]['key'],output=vec.tolist(),absdiff=diff.tolist())
            continue
        buf=[]
        with ThreadPoolExecutor(4) as pool:
            for i in range(0,len(rows),20):
                batch=rows[i:i+20]
                loaded=list(pool.map(get,batch))
                b=metric(model,[im for item in loaded for im in item[0]],False)
                for n,(r,(ims,masks)) in enumerate(zip(batch,loaded)):
                    scores=[]
                    for j in range(3):
                        X,Y,W,H=cv.boundingRect((masks[j]==1).astype('uint8'))
                        det=b[3*n+j]; u,vv,w,h,c=det
                        inter=max(0,min(X+W,u+w/2)-max(X,u-w/2))*max(0,min(Y+H,vv+h/2)-max(Y,vv-h/2))
                        scores.append(view(r['views'][j],det)+[inter/(W*H+w*h-inter+1.e-9)])
                    buf.append(scores)
        dd=np.array(buf);a=d['stats']
        a[:,:,6:8]=dd[:,:,:2];a[:,:,2]=dd[:,:,2];a[:,:,8]=dd[:,:,3]
        a[:,:,4]=(a[:,:,0]>0)&(dd[:,:,2]>=.25)&(dd[:,:,4]>=.50)
        err,dist,_=estimate(d)
        for name in ('test','stress','arcs'):
            m=d['part']==name;ok=a[m];tp=ok[:,:,4]>0
            out[v][name]=dict(precision=float(tp.sum()/(ok[:,:,2]>=.25).sum()),recall=float(tp.sum()/ok[:,:,0].sum()),p50_px=float(np.median(err[m][tp&(ok[:,:,1]==0)])),
                within5=int((m&~d['empty']&(dist<=5)).sum()),absent_fp=int(((ok[:,:,0]==0)&(ok[:,:,2]>=.25)).sum()))
        print(out[v],flush=True)
    Path('eval/speed.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
