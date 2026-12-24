import cv2 as cv,numpy as np,torch
from vision import Reader
from projection import project
from pathlib import Path
root=Path("twin_v2/select_v8")
net=Reader('/det/vision.pt','cuda')
for k,name in enumerate(["s_Y_-5","s_D_-5"],1):
 a=np.load(root/(name+'.npz'));v=a['vision'];uv=project(v[:,1:4],1)-[64,0]
 imgs=np.stack([cv.imread(str(root/f"cache/{k}_{j:04}.png"))[:,:,::-1] for j in range(len(v))])
 bg=np.median(imgs[::8],axis=0).astype(np.uint8)
 full=[];masked=[];causal=[];negative=[]
 for j,x in enumerate(imgs):
    x0,y0=np.rint(uv[j]).astype(int)
    mask=np.zeros(x.shape[:2],np.uint8)
    cv.circle(mask,(x0,y0),16,1,-1)
    z=x.copy();z[mask==0]=105
    masked.append(z)
    full.append(x)
    # static clutter removal by background subtraction
    diff=np.max(cv.absdiff(x,bg),axis=-1)
    keep=cv.dilate((diff>30).astype(np.uint8),np.ones((7,7),np.uint8))
    zz=x.copy();zz[keep==0]=105
    causal.append(zz)
    neg=bg.copy();neg[mask==0]=105;negative.append(neg)
 for key,a0 in [('orig',full),('oracle16',masked),('median',causal),('neg',negative)]:
    b=np.vstack([net.batch(a0[j:j+16])[0][:,0] for j in range(0,len(v),16)])
    e=np.linalg.norm(b[:,:2]-.5-uv,axis=1)
    ok=(e<10)&(b[:,4]>=.25)
    print(name,key,[(sum(ok&m),sum(m),sum((b[:,4]>=.25)&~ok&m)) for m in [(uv[:,1]<80),(uv[:,1]>=80)&(uv[:,1]<165),uv[:,1]>=165]])

