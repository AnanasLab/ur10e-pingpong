import cv2 as cv,numpy as np,sys
from pathlib import Path
from vision import Reader,WINDOWS,decode,infer_pose
r=Reader('/det/vision.pt','cuda')
cv.setNumThreads(1)
def grip():
    records=[]
    for f in sorted(Path('frames').glob('grip*.npz')):
        pack=np.load(f)
        boxes,masks=r.batch([pack['im%d'%j] for j in range(3)])
        prob=[decode(masks[j,1],boxes[j,1],w[2]) if boxes[j,1,4]>=.50 else None for j,w in enumerate(WINDOWS)]
        pred=infer_pose(prob,'/det/pose.npz')
        records.append([int(f.stem[4:]),*boxes[:,1,4],int(pred is not None)])
    np.savetxt('legacy_pose.csv',records,delimiter=',')
    v=np.array(records);print(len(v),'grips, pad conf max, usable',v[:,1:4].max(0),v[:,-1].sum())
def run(i):
    n=len(np.load('frames/seq%d.npz'%i)['stamp'])
    boxes=[]
    for k in range(0,n,12):
        batch=[cv.imread('frames/%d_%04d_%d.png'%(i,t,j))[:,:,::-1] for t in range(k,min(n,k+12)) for j in range(3)]
        boxes.extend(r.batch(batch)[0])
    out=np.array(boxes).reshape(n,3,2,5)
    np.save('frames/boxes%d.npy'%i,out)
    print(i,n,'raw',np.mean(out[:,:,0,4]>=.25,axis=0))
if __name__=='__main__':
    for i in range(1,int(sys.argv[1])+1):run(i)
    grip()

