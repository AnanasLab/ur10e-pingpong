"""Batch inference on a completed RGB capture, no robot interface."""
import numpy as np, cv2 as cv,sys
from pathlib import Path
from vision import Reader, WINDOWS
cv.setNumThreads(1)
out=Path(sys.argv[1])
dev=sys.argv[2]
model=Reader('vision.pt',dev)
n=64 if dev=='cuda' else 12
for j,(x,y,s) in enumerate(WINDOWS):
    t=np.load(out/f'time{j}.npy')
    rgb=np.load(out/f'rgb{j}.npy',mmap_mode='r')
    assert len(rgb)==len(t)
    path=out/f'box{j}.npy'
    if path.exists() and np.load(path).shape==(len(rgb),2,5):continue
    boxes=np.concatenate([model.batch(rgb[k:k+n,y:y+s,x:x+s])[0] for k in range(0,len(rgb),n)])
    np.save(path,boxes)
    ok=boxes[:,0,4]>=.25
    ball=boxes[:,0]
    motion=ok & (abs(ball[:,1]-[164,208,168][j])>10)
    inds=np.flatnonzero(motion)
    print(j,len(rgb),int(ok.sum()),'away from start',len(inds),flush=True)
    if len(inds):
        print([(round(t[a[0],0]-t[0,0],2),round(t[a[-1],0]-t[0,0],2),int(len(a))) for a in np.split(inds,np.flatnonzero(np.diff(inds)>16)+1)][:12],flush=True)
