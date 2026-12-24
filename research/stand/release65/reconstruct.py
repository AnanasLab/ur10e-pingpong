"""Recompute centers using the saved D405 rays and the same raw contour samples."""
from check import *
import sys
sys.path.insert(0,str(here.parent))
from fit import root,points,unit,c0,Tracker,tip,basis,R,fit
from geom import p
F=np.eye(3); F[:2,:2]=basis
axes=R.T@F
base=tip-c0[:3,3]
def cone(U):
    z=base+R[2]*105.
    v=z/np.linalg.norm(z)
    h=np.sqrt(1.-(105./np.linalg.norm(z))**2)
    for scale in [.010,.008,.006,.004,.003]+[.0015]*12:
        w=1/(1+((U@v-h)/scale)**2)
        center=np.average(U,axis=0,weights=w)
        d=U-center
        v=np.linalg.eigh((d.T*w)@d)[1][:,0]
        v*=np.sign(v@center)
        h=v@center
    return v/np.sqrt(1.-h**2)
def depth(name,C,radius):
    M=np.array(p['T'][name+'_inner_finger_pad'])
    local=(C-M[:3,3]*1000)@M[:3,:3]
    outside=np.maximum(abs(local)-[13.5,32.5,3.75],0)
    return radius-mag(outside)
def reconstruct():
    t=Tracker(c0)
    frames=np.load(root/'held-frames.npy',mmap_mode='r')
    original=np.loadtxt(root/'position.csv',delimiter=',',skiprows=1)
    U=[unit(points(t,im),True) for im in frames]
    unit_center=np.stack([cone(u) for u in U])
    assert np.allclose(mag(unit_center*105-base),np.loadtxt(root/'apparent.csv',delimiter=',',skiprows=1)[:,1],atol=.00001)
    fixed=np.stack([fit(u,r) for u in U])
    xyz=(unit_center*r-base)@axes
    data=np.column_stack([np.arange(len(U)),original[:,:2],fixed[:,:2],xyz,depth('right',unit_center*r+c0[:3,3],r),depth('left',unit_center*r+c0[:3,3],r),fixed[:,3]])
    write('centers.csv','frame,old_x,old_y,hard65_x,hard65_y,free65_x,free65_y,free65_z,nominal_right_overlap,nominal_left_overlap,hard65_inliers',data)
    a=[]
    for cm in [64,64.5,65,65.5,66]:
        rad=cm*10/(2*np.pi)
        X=(unit_center*rad-base)@axes
        m=mag(moving(X[:,:2]))
        a.append([cm,rad,*np.percentile(rad-X[:,2],[5,50,95]),np.median(rad-mag(X)),*np.percentile(m,[0,50,100]),sum(m<=4)])
    write('sensitivity.csv','circ_cm,r_mm,drop_p05,drop_med,drop_p95,radial_deficit,xy_min,xy_med,xy_max,windows_le4',np.asarray(a))
if __name__=='__main__':reconstruct();replay()
