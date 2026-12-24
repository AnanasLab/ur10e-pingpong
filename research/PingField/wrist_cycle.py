"""Offline geometry only. bash localbench wrist_cycle.py
All modes have the same z(t) and the same velocity at the centred contact.
No hardware API or motion commands. No motor dynamics, friction or collisions.
"""
import csv
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize_scalar
from observed import frame, blade, Q, jac, cycle, root

P,R,J=blade(frame(Q))
A=J[3:,3].copy()
def slope(k):
    return np.linalg.solve(J, np.r_[0.,0.,1.,A*k])
mixed=minimize_scalar(lambda k:np.max(np.abs(slope(k))), bounds=(-2.2,0),method='bounded').x
print('tilt rate, rad/m',mixed,'vertical coefficients, rad/m',slope(mixed))
modes={'J4':(3,None),'J2':(1,None),'straight':(None,0.),'mixed':(None,mixed)}

def sample(z,mode):
    j,k=modes[mode]
    if j is not None:
        q=Q.copy()
        q[j]+=z/J[2,j]
    else:
        q=Q+slope(k)*z
        target=Rotation.from_rotvec(A*k*z).as_matrix()@R
    for _ in range(7):
        f=frame(q)
        p,B,jacp=blade(f)
        err=P+np.array([0.,0.,z])-p
        if j is not None:
            if abs(err[2])<2.e-13: break
            q[j]+=err[2]/jacp[2,j]
        else:
            residual=np.r_[err,Rotation.from_matrix(target@B.T).as_rotvec()]
            if np.linalg.norm(residual)<2.e-13: break
            q+=np.linalg.solve(jacp,residual)
    else:
        raise ArithmeticError('IK failed')
    return q,p-P,-B[:,1],f['tcp'][:3,3]

def evaluate(h,e,mode,n):
    c=cycle(h,e)
    T,u=c['T_s'],c['v_hit']
    dt=T/n
    w=2*np.pi/T
    phase=np.arange(n)*2*np.pi/n
    # Symmetry about turning points avoids repeated inverse solves.
    idx=np.rint(np.arcsin(np.sin(phase))*n/(2*np.pi)).astype(int)
    states=[sample(u/w*np.sin(i*2*np.pi/n),mode) for i in range(-n//4,n//4+1)]
    q,p,normal,tcp=(np.array(s)[idx+n//4] for s in zip(*states))
    def diff(a):
        return (np.roll(a,-1,0)-np.roll(a,1,0))/(2*dt)
    def norm(a):
        return np.linalg.norm(a,axis=-1)
    def maxabs(a):
        return np.max(abs(a))
    dq=diff(q)
    ddq=diff(dq)
    v=diff(p)
    tcp_v=diff(tcp)
    if maxabs(p[:,2]-u/w*np.sin(phase))>1.e-10 or abs(v[0,2]-u)>0.00005:
        raise ArithmeticError('Stroke mismatch')
    normal_error=np.rad2deg(np.arccos(np.clip(np.einsum("ij,j->i",normal,-R[:,1]),-1.,1.)))
    ratio=norm(tcp_v[0])/u
    ceiling=min(.08/ratio, .14*u/maxabs(dq[0]), .24*u/norm(dq[0]))
    return dict(**c,mode=mode,apex_travel_mm=1000*u/w,
          peak_joint_speed_deg_s=np.rad2deg(maxabs(dq)),peak_joint_acc_deg_s2=np.rad2deg(maxabs(ddq)),
          peak_tilt_deg=normal_error.max(),peak_xy_mm=1e3*max(norm(p[:,:2])),
          contact_xy_mm_s=1e3*norm(v[0,:2]),tcp_contact_m_s=norm(tcp_v[0]),tcp_max_m_s=max(norm(tcp_v)),
          contact_angular_deg_s=np.rad2deg(norm(J[3:]@dq[0])),
          peak_tcp_acc=max(norm(diff(tcp_v))),peak_paddle_az=maxabs(diff(v)[:,2]),
          velocity_bound_at_contact_profile80=ceiling,peak_delta_deg=np.rad2deg(maxabs(q-Q)),
          q2_peak_acc_deg_s2=np.rad2deg(maxabs(ddq[:,1])),q4_peak_acc_deg_s2=np.rad2deg(maxabs(ddq[:,3])))

if __name__=='__main__':
    # Triangle inequality for nominal centre velocity, even with arbitrary joint coupling.
    jr_delta=J[2]-jac(frame(Q))[2]
    print('Bound with TCP cap and adapter joint norm cap (m/s)',.08+.24*np.linalg.norm(jr_delta))
    print('J4, from rest at 800 deg/s^2, vertical m/s^2',abs(J[2,3])*np.deg2rad(800))
    rows=[]
    for e in (.78,.9,.72):
        for mode in modes:
            r=evaluate(.30,e,mode,512)
            rows.append(r)
            print(e,mode,'dq / ddq / tilt / xy / vxy / TCP / bound / peak q', *(round(r[field],4) for field in ('peak_joint_speed_deg_s','peak_joint_acc_deg_s2','peak_tilt_deg','peak_xy_mm','contact_xy_mm_s','tcp_max_m_s','velocity_bound_at_contact_profile80','peak_delta_deg')),flush=True)
    with (root/'wrist_cycle.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,7) if k!='mode' else v for k,v in row.items()})
