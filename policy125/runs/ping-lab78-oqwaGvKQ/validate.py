"""Reproduce small recorded swings and check passive restitution under dynamic load."""
from plant import *
import csv
from sorbonne_control import control as ctrl
def z(q):
    from sorbonne.model import fk
    F=fk(q,181)['tool0']
    return F[:,2,3]+np.einsum('ij,j->i', F[:,2,:3],np.array([.001741886,-.006,.36]))
def rms(x):
    return float(np.mean(x*x)**.5)
def check():
    from identify import datafiles,read
    out=[]
    for group,f in datafiles():
        q,u,v=read(f)
        p=Plant([0.,0.,.47,0,0,0,0,0,0])
        p.q[:]=q[0]
        p.buf[:]=q[0]
        y=[];vel=[]
        for goal in u:
            y.append(p.q.copy());vel.append(p.v.copy())
            # No real ball is used for these open-loop replays.
            p.ball.qpos[:3]=P+[0,0,.7];p.ball.qvel[:]=0
            p.step(goal)
        y=np.array(y);vel=np.array(vel)
        A=z(q);B=z(y)
        va=(z(q+1e-4*v)-A)/1e-4
        vb=(z(y+1e-4*vel)-B)/1e-4
        valid=np.where(np.max(np.abs(u-u[0]),axis=1)>.0001)[0]
        ix=slice(valid[0],None)
        row=dict(sample=group,file=str(f),joint_rmse_mrad=1e3*rms(y[ix]-q[ix]),height_rmse_mm=1e3*rms(A[ix]-B[ix]),vz_rmse_mm_s=1e3*rms(va[ix]-vb[ix]),recorded_peak=va.max(),model_peak=vb.max())
        print(group, [round(k,4) for k in list(row.values())[2:]])
        out.append(row)
    with open('validation.csv','w') as f:
        wr=csv.DictWriter(f,fieldnames=out[0]);wr.writeheader();wr.writerows(out)
def calibrate():
    result=[]
    for h in np.linspace(.225,.48,40):
        p=Plant([0.,0.,h+.02+HALF-.006,0,0,0,0,0,0]);q=p.q.copy()
        p.log_vertical=True
        for _ in range(50):
            p.step(q)
        vel=p.vertical
        result.append((h,max(vel)/-min(vel)))
    print('e, passive',np.percentile(np.array(result)[:,1],[0,10,50,90,100]))
    np.savetxt(os.getenv('LABEL',BLADE)+'-passive.csv',result,delimiter=',',header='height_m,measured_e',comments='')
if __name__=='__main__':check();calibrate()
