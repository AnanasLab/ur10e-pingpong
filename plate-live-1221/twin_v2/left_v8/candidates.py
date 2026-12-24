from vision import Reader
import torch,cv2 as cv,numpy as np,csv
from pathlib import Path
out=Path("twin_v2/left_v8")
net=Reader('/det/vision.pt','cuda')
cv.setNumThreads(1)
@torch.inference_mode()
def infer(src):
 a=torch.from_numpy(np.stack([cv.resize(x,(384,384)) for x in src])).cuda().permute(0,3,1,2).half()/255
 p=net.model(a)[0]
 _,idx=p[:,4].topk(64,dim=-1)
 b=p[:,:5].transpose(1,2).gather(1,idx[:,:,None].expand(-1,-1,5)).float().cpu().numpy()
 b[:,:,:4]*=320/384
 return b
for f in sorted(Path('logs').glob('real-*/rally.npz')):
 d=f.parent
 if not all((d/k).exists() for k in ['detections.bin','epoch.txt','left.csv','left.mp4']):continue
 a=np.load(f)
 if 'forecasts' not in a or len(a['forecasts'])<1:continue
 fc=a['forecasts'];ep=float((d/'epoch.txt').read_text())
 b=np.fromfile(d/'detections.bin')
 if b.size%19:continue
 b=b.reshape(-1,19);b=b[(b[:,0]-ep>fc[0,0]-.35)&(b[:,0]-ep<fc[-1,0])]
 if not len(b):continue
 t=np.loadtxt(d/'left.csv',skiprows=1,delimiter=',')[:,2]
 ids=np.searchsorted(t,b[:,2]-.0001).clip(0,len(t)-1)
 m=abs(t[ids]-b[:,2])<.0002
 if not m.any():continue
 ids=ids[m];b=b[m]
 v=cv.VideoCapture(str(d/'left.mp4'));v.set(1,int(min(ids)))
 boxes=[];src=[];i=min(ids);sel=set(ids)
 while i<=max(ids):
  ok,x=v.read()
  if not ok:break
  if i in sel:src.append(x[:320,64:384,::-1].copy())
  if len(src)==32:boxes.extend(infer(src));src=[]
  i+=1
 if src:boxes.extend(infer(src))
 v.release()
 if not boxes:continue
 u=np.searchsorted(np.unique(ids),ids)
 np.savez_compressed(out/('cand-'+d.name+'.npz'),b=b[u<len(boxes)],pred=np.array(boxes)[u[u<len(boxes)]])
 print(d.name,len(boxes))

