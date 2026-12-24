from data import *
import sys
sys.path.insert(0,'vision49_live')
from correct import *
def fitopt():
    a=np.load(folder/'res-train.npy')
    return np.array([[y,*np.median(a[abs(a[:,5]-y)<10,:2],axis=0)] for y in range(70,201,10)])
def build(group,cal):
    s=samples(group)
    X=[];Y=[]
    for n,r,tm,start,buf,raw,F,p in s:
        X.append(design(p,raw,start,buf,np.array([.1,-.98,.21208]),cal))
        Y.append(r[1:3]-[.1,-.98])
    return np.array(X),np.array(Y)
def scores(y):
    mm=y*1000
    return np.round(np.r_[np.median(mm,axis=0),np.percentile(np.linalg.norm(mm,axis=1),[50,95]),sum(np.linalg.norm(mm,axis=1)>20)],2)
def ridge(A,b,pen):
    w=np.ones(len(A));I=np.eye(A.shape[1]);I[0,0]=0
    for _ in range(8):
        M=A.T*w
        W=np.linalg.solve(M@A+pen*I,M@b)
        w=1/np.sqrt(1+(np.linalg.norm(A@W-b,axis=1)/.006)**2)
    return W
if __name__=='__main__':
    cal=fitopt()
    tr,y=build('train',cal);va,z=build('val',cal)
    for k in range(0,10,2):
        e=tr[:,k:k+2]-y;d=va[:,k:k+2]-z
        print(k,scores(e),scores(d),scores(d-np.median(e,axis=0)))
    A=np.stack(list(map(features,tr)));B=np.stack(list(map(features,va)))
    for n in (7,11,17):
        for l in (2,10,40,100):
            W=ridge(A[:,:n],y-tr[:,:2],l)
            print(n,l,scores(tr[:,:2]+A[:,:n]@W-y),scores(va[:,:2]+B[:,:n]@W-z))

    print('max weights',np.round(ridge(A,y-tr[:,:2],2)*1000,2))
