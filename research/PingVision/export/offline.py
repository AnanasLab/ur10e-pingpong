"""CPU-only check on a recording without the target objects. Does not open a camera."""
import argparse,sys,torch,json
import numpy as np,cv2 as cv
from pathlib import Path
from vision import Reader,WINDOWS
def run(src,model):
    frames=np.load(src,mmap_mode='r')
    x,y,s=WINDOWS[0]
    assert frames.shape[1:]==(240,424,3) and frames.dtype==np.uint8
    out=[]
    for i in range(0,len(frames),12):
        rgb=[f[y:y+s,x:x+s,::-1] for f in frames[i:i+12]]
        pred,_=model.batch(rgb)
        out.extend(pred[:,:,4])
    out=np.array(out)
    return dict(n=len(out),ball_fp=int((out[:,0]>=.25).sum()),rubber_fp_at_025=int((out[:,1]>=.25).sum()),rubber_fp_at_050=int((out[:,1]>=.50).sum()),max_scores=[float(v) for v in out.max(0)])
if __name__=='__main__':
    torch.set_num_threads(4);cv.setNumThreads(1)
    m=Reader('vision.pt')
    print(json.dumps(run(sys.argv[1],m),indent=2))
