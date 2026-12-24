"""Identify the aligned mounts, reflected inertias and impact response in the full model."""
from pathlib import Path
import numpy as np,json
from winter150 import *
from sorbonne.model import cameras
from multiprocessing import Pool
from scipy.spatial.transform import Rotation
out=Path(__file__).parent
rows=list(map(json.loads,open('mounts150.jsonl')))
def calc(i):
    c=episode(rows[i]['seed'])
    b=Bench(c,contact_hz=24000)
    try:
        assert b.grip()
        b.goal=q=np.array(rows[i]['goal'])
        for _ in range(160):b.advance()
        b.base=b.d.time
        for _ in range(300):b.advance()
        m,d=b.m,b.d
        F=ctrl.poses(ctrl.target(q,WIDTH)); wrist=cameras(F)['wrist']
        # Positions relative to the nominal striking surface.
        frame=lambda T:np.r_[T[:3,3]-FACE,T[:3,:3].T.ravel()]
        raw=b.racket.qpos[:3].copy()-FACE
        norm=b.R.copy()
        p0=F['tool0'][:3,3]
        p=raw+FACE
        A=d.xaxis[:6].copy();O=d.xanchor[:6].copy()
        Jz=np.cross(A,p-O).T
        M=np.empty((m.nv,m.nv))
        mj.mj_fullM(m,d,M)
        M=M[:6,:6].copy()
        H=np.zeros((3,6));P=np.zeros((3,6))
        for k in range(2,m.nbody):
            if k==m.body('ball').id:continue
            R=d.ximat[k].reshape(3,3)
            I=(R*m.body_inertia[k])@R.T
            pos=d.xipos[k]
            if k==m.body('racket').id:
                Jr=A.T;J=np.cross(A,pos-O).T
                M+=m.body_mass[k]*J.T@J+Jr.T@I@Jr
            else:
                J=np.zeros((3,m.nv));Jr=np.zeros_like(J)
                mj.mj_jacBodyCom(m,d,J,Jr,k)
                J=J[:,:6];Jr=Jr[:,:6]
            h=m.body_mass[k]*J
            P+=h;H+=np.cross(pos,h.T).T+I@Jr
        # The rigid model of the plate follows the *actual* resting robot angles.
        from0=np.r_[q,b.q-q,(O-FACE).ravel(),A.ravel(),raw,norm.T.ravel(),frame(wrist),F['tcp'][:3,3]-FACE,M.ravel(),P.ravel(),H.ravel(),d.qfrc_bias[:6]+b.weight[2]*b.J[2,:6],m.actuator_ctrlrange[:,1]]
        trials=[]
        if i>=40:
            rng=np.random.default_rng(i+913310)
            b.base=b.d.time-12.
            for j in range(6):
                x,y=rng.uniform(-.074,.074,2)
                v=rng.uniform(1.,3.55)
                e=rng.uniform(.77,.93);b.cfg['e']=e;b.cfg['field']=np.zeros((5,5))
                b.ball.qpos[:3]=b.racket.qpos[:3]+b.R@np.array([x,y,.020+rng.uniform(.001,.0035)])
                b.ball.qvel[:3]=b.R@np.r_[rng.uniform(-.22,.22,2),-v]
                b.ball.qvel[3:]=rng.uniform(-8.,8.,3)
                w=b.ball.qvel[3:].copy();vi=b.R.T@b.ball.qvel[:3]
                tang=vi[:2]+.02*np.cross([0,0,1.],b.R.T@w)[:2]
                for _ in range(2):b.advance()
                vf=b.R.T@b.ball.qvel[:3]
                if vf[2]>.1:
                    a=(vf[2]+9.81*.014)/(v+.02)
                    frac=(vi[:2]-vf[:2])@tang/(tang@tang+1e-8)
                    trials.append([i,x,y,v,e,a,frac,b.friction,b.cfg['torsion']])
                b.ball.qpos[:3]=FACE+[0.,0.,.9];b.ball.qvel[:]=0.
                for _ in range(17):b.advance()
        return from0,trials
    finally:b.close()
if __name__=='__main__':
    with Pool(8) as pool:r=pool.map(calc,range(len(rows)))
    mounts=np.array([a for a,_ in r])
    tr=np.array([x for _,t in r for x in t])
    np.save(out/'mounts.npy',mounts);np.save(out/'contact.npy',tr)
    print(mounts.shape,'dq',np.percentile(mounts[:,6:12],[0,50,100],axis=0),'plate',np.percentile(mounts[:,48:51],[0,50,100],axis=0))
    print('contacts',tr.shape,'percentiles e_eff-e, slip',np.percentile(np.c_[tr[:,5]-tr[:,4],tr[:,6]],[5,25,50,75,95],axis=0))
    for k in range(5):
        d=tr[(np.hypot(tr[:,1],tr[:,2])//.02)==k]
        print(k,len(d),np.median(d[:,5]-d[:,4]),np.median(d[:,6]))
    print('mount0',mounts[0][:75])
    np.save(out/'test_cases.npy',np.array([np.r_[i%40,c["delay"],c["height"],c["xy"],c["velocity"],c["spin"],c["phase"],c["e"],np.ravel(c["field"]),c["mu"],c["torsion"],c["response"],c["drag"],c["exposure_ms"],c["camera_ms"],c["gamma"],np.ravel(c["wb"]),c["gain"],c["jitter"],c["drop"],c["phase_camera"]] for i in range(944000,944100) for c in [episode(i)]]))

