"""Constant per-episode error relative to the gripper, hidden from the policy."""
import torch as t
import math
from stroke import basis
from arm import mv

# In the tool's u,v,n blade basis the nominal pad centre is 129 mm along v
# and 6 mm above the handle centre. This matches the Sorbonne task.
def mount(r,shift_max=.005):
    # 15% truly nominal, 10% translation only, 75% tilted and translated.
    g,b,phi,turn,z,az,rho=r.split(1,1)
    shift=(g>=.15).float()
    rotate=(g>=.25).float()
    z=2*z-1
    rho=shift*shift_max*rho.pow(1/3)
    az=az*(2*math.pi)
    radial=(1-z*z).clamp_min(0).sqrt()
    delta=rho*t.cat([radial*t.cos(az),radial*t.sin(az),z],1)
    # Tilt uniformly in degrees, azimuth uniform. A twist about the normal
    # uses the remaining angular budget. Full SO(3) angle is at most 5 deg.
    tilt=rotate*b*5
    twist=rotate*(turn*2-1)*(25-tilt*tilt).clamp_min(0).sqrt()
    beta=tilt*(math.pi/180)
    gamma=twist*(math.pi/180)
    phi=phi*(2*math.pi)
    ax=t.cos(phi); ay=t.sin(phi)
    c=t.cos(beta); s=t.sin(beta)
    ux=-t.sin(gamma); uy=t.cos(gamma)
    dot=ux*ax+uy*ay
    v=t.cat([ux*c+ax*dot*(1-c),uy*c+ay*dot*(1-c),(ax*uy-ay*ux)*s],1)
    n=t.cat([ay*s,-ax*s,c],1)
    d=delta+.129*v+.006*n
    off=t.cat([d[:,0:1],d[:,1:2]-.129,d[:,2:3]-.006],1)
    group=t.where(g<.15,0.,t.where(g<.25,1.,2+tilt.floor().clamp_max(4)))
    return t.cat([off,n,tilt,twist,delta,group],1)

def face(f,grip):
    B=basis(f[5])
    return f[0]+mv(B,grip[:,:3]),mv(B,grip[:,3:6])
