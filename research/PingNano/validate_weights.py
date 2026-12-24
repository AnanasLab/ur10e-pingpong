"""Independent local smoke test on actual image files and the checkpoint being delivered."""
from pathlib import Path
from detector import PingDetector,KEYS,WINDOWS
import numpy as np, cv2 as cv, torch,json
torch.set_num_threads(4)
d=PingDetector(device='cpu')
samples={r['key']:r for p in Path().glob('meta?.jsonl') for r in map(json.loads,p.read_text().splitlines()) if r['split']=='test'}
n=0
for i in range(40,48):
    t=f'e{i:02d}_002_';frames={}
    for j,k in enumerate(KEYS):
        x,y,s=WINDOWS[j]
        rgb=np.zeros((240,424,3) if not j else (480,640,3),dtype=np.uint8)
        path='data/images/test/'+t+k+'.jpg'
        rgb[y:y+s,x:x+s]=cv.imread(path)[:,:,::-1]
        frames[k]=(samples[t+k]['t'],rgb)
    detections=d.predict(frames)
    for q in detections:
        r=samples[t+q['camera']]
        assert q['exposure_s']==r['t']
        if r['status']!='full':continue
        gt=np.mean(np.array(r['gt']).reshape(2,2),0)+[r['x'],r['y']]-.5
        assert np.linalg.norm(gt-[q['u'],q['v']])<3
        n+=1
assert n>=16
print('verified',n)
