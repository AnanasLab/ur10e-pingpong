"""Audit impact spikes separately from commanded joint acceleration."""
from scipy.spatial.transform import Rotation
from sorbonne.model import fk
import sys,numpy as np,json
for name in sys.argv[1:]:
    z=np.load(name+'-trace.npz')
    out=[]
    for j in range(72,96):
        q=z[str(j)]
        dt=.008
        v=q[:,20:26];a=np.diff(v,axis=0)/dt
        clock=q[1:,38,None]
        contact=q[q[:,39]>0];tc=contact[:,38]+contact[:,39]-dt
        near=abs(clock-tc).min(1)<=.024
        F=fk(q[:,:6],181)['tool0']
        x=F[:,:3,3]+np.einsum('ijk,k->ij',F[:,:3,:3],[.001741886,-.0031,.36])
        y=q[:,13:16]+Rotation.from_quat(q[:,[17,18,19,16]]).apply([0,-.129,.0031])
        drift=np.einsum('ijk,ij->ik',F[:,:3,:3],y-x)*1000
        amp=np.linalg.norm(drift,axis=1)
        out.append([abs(a).max(),abs(a[~near]).max(),*(abs(a).max(0)),amp.max(),*drift[-1],float(near[np.unravel_index(abs(a).argmax(),a.shape)[0]])])
    data=np.array(out)
    print(name,'peak, peak outside 24ms, J1..6, max drift, final offset, impact peak')
    print(np.round(np.percentile(data,[50,100],axis=0),3));print('peaks at impact',data[:,-1].sum())
    np.savetxt(name+'-peaks.csv',data,delimiter=',',header='peak_rad_s2,away_rad_s2,J1,J2,J3,J4,J5,J6,shift_mm,end_x_mm,end_y_mm,end_z_mm,peak_near_impact',comments='')
