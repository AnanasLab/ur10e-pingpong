from vision import Reader
import torch,cv2 as cv,numpy as np,csv,time,sys
from pathlib import Path
root=Path("twin_v2/real_yolo")
old=Reader('/det/vision.pt','cuda')
new=Reader(str(root/'runs/contact/weights/best.pt'),'cuda')
cv.setNumThreads(1)
@torch.inference_mode()
def infer(src):
 a=torch.from_numpy(np.stack([cv.resize(x,(384,384)) for x in src])).cuda().permute(0,3,1,2).half()/255
 both=[]
 for net in [old,new]:
  p=net.model(a)[0]
  idx=p[:,4].topk(64,dim=-1).indices
  idx[:,0]=p[:,4].argmax(-1)
  b=p[:,:5].transpose(1,2).gather(1,idx[:,:,None].expand(-1,-1,5)).float().cpu().numpy()
  b[:,:,:4]*=320/384;both.append(b)
 return np.stack(both,axis=1)
sessions=[r['session'] for r in csv.DictReader(open(root/'split.csv')) if r['group']=='test']
for name in sessions:
 d=Path('logs')/name
 b=np.load(root.parent/'left_v8'/('cand-'+name+'.npz'))['b']
 t=np.loadtxt(d/'left.csv',skiprows=1,delimiter=',')[:,2]
 ids=np.searchsorted(t,b[:,2]-.0001).clip(0,len(t)-1)
 assert np.max(abs(t[ids]-b[:,2]))<.0002
 v=cv.VideoCapture(str(d/'left.mp4'));v.set(1,int(min(ids)))
 boxes=[];src=[];sel=set(ids)
 for i in range(min(ids),max(ids)+1):
  ok,x=v.read()
  if not ok:raise RuntimeError(name)
  if i in sel:src.append(x[:320,64:384,::-1].copy())
  if len(src)==48:boxes.extend(infer(src));src=[]
 if src:boxes.extend(infer(src))
 v.release()
 u=np.searchsorted(np.unique(ids),ids)
 np.save(root/('boxes-'+name+'.npy'),np.array(boxes)[u])
 print(name,len(b),flush=True)
print('complete')

# Two independent weights in a single detector process, no motion interface
inputs=[np.zeros((j,j,3),np.uint8) for j in (240,320,320)]
for tag in ['old','two']:
 timings=[]
 for i in range(230):
  st=time.perf_counter()
  if tag=='old':old.batch(inputs)
  else:
   old.batch([inputs[0],inputs[2]])
   new.batch([inputs[1]])
  if i>=30:timings.append((time.perf_counter()-st)*1000)
 print(tag,'latency ms',np.percentile(timings,[50,95,99]),flush=True)

