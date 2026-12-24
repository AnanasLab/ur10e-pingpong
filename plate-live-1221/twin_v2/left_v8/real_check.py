from fusion import *
from sorbonne.model import fk,last,cameras
from projection import project
root=Path("twin_v2/left_v8")
records=[];active=[]
for f in sorted(Path('logs').glob('real-*/rally.npz')):
 d=f.parent
 if not all((d/k).exists() for k in ['detections.bin','epoch.txt','left.csv','left.mp4']):continue
 a=np.load(f)
 if 'forecasts' not in a or len(a['forecasts'])<1:continue
 fc=a['forecasts'];st=a['steps']
 if st.shape[1]<9:continue
 raw=np.fromfile(d/'detections.bin')
 if raw.size%19:continue
 ep=float((d/'epoch.txt').read_text());b=raw.reshape(-1,19)
 b=b[(b[:,0]-ep>fc[0,0]-.35)&(b[:,0]-ep<fc[-1,0])]
 if not len(b):continue
 active.append(b)
 t=b[:,1:4]-ep-np.array(json.load(open('plate_lag_v2.json'))['lag_seconds'])
 idx=np.where((b[:,8]>.45)&(b[:,18]>.45)&(np.ptp(t,axis=1)<.012))[0]
 if not len(idx):continue
 links=fk(st[np.searchsorted(st[:,0],t[idx,0]).clip(0,len(st)-1),3:9],180)
 for j,i in enumerate(idx):
  boxes=b[i,4:].reshape(3,5)
  if view(0,boxes[0]) is None or view(2,boxes[2]) is None:continue
  CAMS[0]['T']=cameras({k:m[j] for k,m in links.items()})['wrist']
  h=Tracker().push(t[i],[False,True,False],boxes)
  if h is None:continue
  p=h[1]
  if np.linalg.norm(p[:2]-[.1,-.98])>.22 or not .17<p[2]<.85:continue
  if max(np.linalg.norm(project(p,k)[0]-view(k,boxes[k])) for k in [0,2])>5:continue
  uv=project(p,1)[0]-OFF[1]
  if np.minimum(uv,320-uv).min()<13:continue
  records.append([d.name,b[i,2],*uv,*boxes[1]])
print('runs',len(active),'frames',sum(map(len,active)))
b=np.vstack(active)
print('raw .25', (b[:,[8,13,18]]>=.25).mean(0))
print('right proxy: y,count,left conf,left size plausible')
for y in range(0,240,40):
 m=(b[:,18]>.45)&(b[:,15]>=y)&(b[:,15]<y+40)&(b[:,16]>7)&(b[:,16]<32)
 print(y,sum(m),sum(m&(b[:,13]>=.25)),sum(m&(b[:,13]>=.25)&(b[:,11]>7)&(b[:,11]<32)))
import csv
with open(root/'pairs.csv','w') as f:csv.writer(f).writerows(records)
print('independent',len(records),len(set(r[0] for r in records)))
v=np.array([r[2:] for r in records]);e=np.linalg.norm(v[:,:2]-v[:,2:4]+.5,axis=1)
print(np.percentile(e,[25,50,90,95]))
for y in range(0,240,40):
 m=(v[:,1]>=y)&(v[:,1]<y+40)
 print(y,sum(m),sum(m&(v[:,6]>=.25)),sum(m&(v[:,6]>=.25)&(e<12)))

