from pathlib import Path
import json,sys
import numpy as np
from vision import Reader, WINDOWS, KEYS, decode
# Diagnostic on archived captures. Score only confident objects and interior of the ball.
model=Reader()
out=Path(sys.argv[1]); result={}
for j,(x,y,s) in enumerate(WINDOWS):
    rgb=np.load(out/f'rgb{j}.npy',mmap_mode='r')
    xx,yy=np.meshgrid(np.arange(s)+.5,np.arange(s)+.5)
    rows=[]
    for start in range(0,len(rgb),12):
        patches=rgb[start:start+12,y:y+s,x:x+s]
        boxes,logits=model.batch(patches)
        for b,l,im in zip(boxes,logits,patches):
            if b[0,4]<.25 or b[1,4]<.5:continue
            ball,rubber=[decode(mask,bb,s)>.5 for mask,bb in zip(l,b)]
            u,v,w,h=b[0,:4]
            core=((xx-u)/(.4*w))**2+((yy-v)/(.4*h))**2 <= 1
            if min(ball.sum(),rubber.sum(),core.sum())<1:continue
            rows.append([rubber.sum(),ball.sum(), (rubber&ball).sum(), (rubber&core).sum()/rubber.sum(), (rubber&ball).sum()/rubber.sum(),(ball&core).sum()/core.sum()])
    result[KEYS[j]]=dict(n=len(rows),median=np.median(rows,0).tolist(),p95=np.percentile(rows,95,axis=0).tolist()) if rows else dict(n=0)
print(result)
(out/'overlap.json').write_text(json.dumps(result,indent=2))
