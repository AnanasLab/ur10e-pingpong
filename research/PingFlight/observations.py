"""Prototype observation adapter, one free-flight segment per history. No access to scene truth."""
from arm_forecast import policy_input
from experiment import lens,cv,np,MODES
from rig import ZERO,configure
FIELDS='bat_x bat_y bat_z bat_vx bat_vy bat_vz nx ny nz valid bx by bz vx vy vz dx dy dz aim_x aim_y t_until_hit age n_wrist n_left n_right ray_residual goal_height lag'.split()
def ray(exposure,arrival,j,uv,size,T_world):
    # Convention: T_world maps the optical frame in the lab's oriented image to robot base at exposure.
    if arrival<exposure:raise ValueError('Timestamp domain mismatch')
    K,D=lens(j,size)
    xy=cv.undistortPoints(np.array(uv,dtype=float).reshape(1,1,2),K,D).reshape(2)
    v=T_world[:3,:3]@np.r_[xy,1.]
    return np.r_[exposure,j,T_world[:3,3]-ZERO,v/np.linalg.norm(v),arrival]
def vector(rays,now,q,dq,queue,goal,lag=.070):
    obs=policy_input(np.asarray(rays).reshape(-1,9),now,(q,dq),queue,lag)
    body=np.zeros(17)
    if obs['valid']:
        body=np.r_[obs['ball'],obs['relative_position'],obs['intercept'],obs['age'],obs['counts'],obs['residual_m']]
    a=np.r_[obs['arm'],float(obs['valid']),body,goal,obs['action_time']-now]
    assert len(a)==len(FIELDS) and np.all(np.isfinite(a))
    return a.astype('f')
if __name__=='__main__':
    from score import get_rays
    from rig import Q
    configure()
    with np.load('rays/0-4.npz') as f:d=dict(f)
    # Test API in a stationary pose. Build the queue from FK at the corresponding initial position.
    from rig import ik
    q=ik(ZERO+np.r_[d['arm'],0])
    queue=np.tile(q,(8,1))
    rays=get_rays(d,0,'fast')
    at=vector(rays,0.,q,np.zeros(6),queue,.3)
    seen=vector(rays,.305,q,np.zeros(6),queue,.3)
    np.testing.assert_allclose(seen[:3],np.r_[d['arm'],0],atol=1.e-5)
    assert not at[9] and seen[9]
    for q1 in rays:
        t,j=q1[:2];j=int(j);T=d['T'][j].copy();T[:3,3]+=ZERO
        z=d['data'];size=MODES['fast'][int(j>0)]
        row=z[(z[:,1]==t)&(z[:,2]==j)&(z[:,3]==size[0])&(z[:,5]==3)][0]
        np.testing.assert_allclose(q1,ray(t,q1[-1],j,row[6:8],size,T),atol=1.e-10)
    print(dict(zip(FIELDS,map(float,seen))))
