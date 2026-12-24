"""Equivalent inertia at each aligned pose, with the held plate approximated as rigid."""
import json,numpy as np
from roll150 import mounts
from winter150 import episode,Bench,mj
def one(mount):
    b=Bench(episode(mount['seed']),contact_hz=24000)
    try:
        assert b.grip()
        b.goal=np.array(mount['goal'])
        for i in range(160):b.advance()
        assert b.supported()
        m,d=b.m,b.d
        mj.mj_forward(m,d)
        mass=np.zeros((6,6))
        for j in range(6):
            e=np.zeros(m.nv);e[j]=1.
            y=np.zeros_like(e)
            mj.mj_mulM(m,d,y,e)
            mass[:,j]=y[:6]
        # Generalised mass of the free tool projected onto the arm subspace.
        J=np.zeros((3,m.nv));W=J.copy()
        plate=d.body('racket')
        mj.mj_jac(m,d,J,W,plate.xipos,b.tool)
        r=plate.ximat.reshape(3,3)
        inertia=r@np.diag(m.body('racket').inertia)@r.T
        mass+=b.mass*J[:,:6].T@J[:,:6]+W[:,:6].T@inertia@W[:,:6]
        assert np.allclose(mass,mass.T) and np.min(np.linalg.eigvalsh(mass))>0.
        return mass
    finally:b.close()
ms=np.stack([one(m) for m in mounts()[:40]])
np.save('inertia40.npy',ms)
print('Effective diagonal kg m^2',np.percentile(np.diagonal(ms,axis1=1,axis2=2),[10,50,90],axis=0).round(4))
print('All-axis norm of torques per unit accel',np.median(np.linalg.norm(ms,axis=1),axis=0).round(4))

