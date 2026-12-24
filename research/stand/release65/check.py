"""Offline diagnostic on a single held ball recording. All positions are in mm.
No network, no robot interface. Uses just the controller's linear gain and allocator."""
from pathlib import Path
import numpy as np
from scipy.linalg import solve_discrete_are,expm
here=Path(__file__).resolve().parent
def read(n):return np.loadtxt(here/n,delimiter=',',skiprows=1)
def write(n,s,x):np.savetxt(here/n,x,delimiter=',',header=s,comments='',fmt="%.7f")
r=650/(2*np.pi)
def get_G():
    # Identical design to loop.augmented_gain(20.,.055,.23), not retuned.
    dt=.008
    f=np.zeros((5,5))
    f[0,1]=f[2,3]=f[3,4]=1
    f[1,0],f[1,4]=9.81/.105/(1+2/3),-1/(1+2/3)
    d=expm(f*dt)
    F=np.zeros((5,5)); F[:4,:4]=d[:4,:4]
    b=np.r_[d[:4,4],1.][:,None]
    p=1./(20.*dt)**2
    q=np.diag(np.r_[1./np.array([.002,.04,.055,.23])**2,p])
    R=np.array([[1.+p]]);s=np.zeros((5,1));s[-1,0]=-p
    S=solve_discrete_are(F,b,q,R,s=s)
    return np.linalg.solve(R+b.T@S@b,b.T@S@F+s.T)[0]
K=get_G()
mag=lambda v:np.linalg.norm(v,axis=-1)
def cap(v,lim):return v/np.maximum(1.,mag(v)/lim)[:,None]
def first(mean_mm,wait):
    x=mean_mm*.001
    v=np.zeros_like(x)
    w=np.sqrt(.6*9.81/.105)
    c=np.cosh(w*.008);h=np.sinh(w*.008)/w
    t=wait//8
    for _ in range(t):x,v=c*x+h*v,c*v+w*w*h*x
    u=-K[0]*x-K[1]*v
    slope=x/np.sqrt(np.maximum(.001,.105**2-(x*x).sum(1,keepdims=True)))
    z=-(slope*u).sum(1,keepdims=True)/(1+(slope*slope).sum(1,keepdims=True))
    unconstrained=np.column_stack((u+slope*z,z))
    clipped=cap(cap(unconstrained,1.4),.32)
    return clipped,mag(unconstrained)
def moving(x):return np.lib.stride_tricks.sliding_window_view(x,12,axis=0).mean(axis=-1)
def compare(a,b):
    return np.degrees(np.arccos(np.clip(np.sum(a[:,:2]*b[:,:2],1)/np.maximum(mag(a[:,:2])*mag(b[:,:2]),1e-12),-1.,1.)))
def replay():
    s=read('centers.csv')
    assert len(s)==300 and np.isfinite(s).all()
    xyz=s[:,5:8]
    print('r',r,'nominal minus z',np.percentile(r-xyz[:,2],[5,50,95]),'pad deficits',np.median(s[:,8:10],axis=0))
    print('free XYZ',np.median(xyz,0))
    free=moving(xyz[:,:2])
    for name,i in [('old',1),('hard65',3),('free65',5)]:
        xy=s[:,i:i+2]
        print(name,'instant radial min median max',np.percentile(mag(xy),[0,50,100]),'within4',sum(mag(xy)<=4))
        m=moving(xy)
        print(name,'windows min median max',np.percentile(mag(m),[0,50,100]),'within4',sum(mag(m)<=4))
        a,raw=first(m,64);beta=compare(a,first(free,64)[0])
        print('requested min/med/max',np.percentile(raw,[0,50,100]),'step',np.percentile(mag(a),[0,50,100]),'angle vs free',np.percentile(beta,[5,50,95,100]))
        if i==1:
            block=s[11:,0:1];header='last_frame'
        block=np.column_stack((block,m,mag(m),raw,a,beta))
        header+=','+','.join(name+'_'+t for t in ('x_mm','y_mm','radius_mm','request_m_s2','first_ax','first_ay','first_az','angle_to_free_deg'))
    write('windows.csv',header,block)
    print('old to free shift',np.percentile(mag(moving(s[:,1:3])-free),[5,50,95]))
    print('hard65 to free shift',np.percentile(mag(moving(s[:,3:5])-free),[5,50,95]))
    print('old vs free within4 changed',sum((mag(moving(s[:,1:3]))<=4)!=(mag(free)<=4)))
    print('old vs free >30',sum(block[:,8]>30))
    print('hard65 vs free >30',sum(block[:,16]>30))
    assert np.all(mag(block[:,5:8])<=.320000001)
if __name__=='__main__':replay()
