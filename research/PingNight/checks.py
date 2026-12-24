"""Offline consistency tests. No cameras or physical robot required."""
import json, numpy as np, torch as t
import stroke as st, train
from arm import Arm
from fast import Fast
from inference import infer
from rig import configure,ctrl,Q
from lab import pose,goal

def check():
    t.set_num_threads(1)
    t.manual_seed(451)
    g=np.random.default_rng(481)
    report={}
    # Pose of a held paddle rotated about the tool, and the first 125 Hz command.
    configure()
    arm=Arm(1,'cpu')
    c=ctrl.Controller()
    c.x=ctrl.target(Q,.0285)
    c.frames=ctrl.poses(c.x)
    errors=[]
    for i in range(125):
        p,B,v=pose(c)
        F=arm.fk(arm.planq)
        plan=np.array([[.38,2.3]])
        track=np.zeros((1,11))
        a=np.tanh(g.normal(size=(1,6))*.1)
        target=st.command(p[None],B,p[None],track,plan,.008*i,a)
        dest=goal(c,target[0])
        cmd=arm.goal(arm.planq,arm.planv,F,t.Tensor(target))
        errors.append([np.linalg.norm(F[0].numpy()[0]-p),abs(st.basis(F[5]).numpy()-B).max(),
                     abs(cmd.numpy()[0]-dest).max()])
        c.step(ctrl.target(dest,.0285))
        q,dq=arm.servo(arm.planq,arm.planv,cmd,F)
        arm.planq.copy_(q)
        arm.planv.copy_(dq)
    c.close()
    report['125ticks_max_m_rotation_matrix_entry_joint_goal_rad']=np.max(errors,0).tolist()
    assert report['125ticks_max_m_rotation_matrix_entry_joint_goal_rad'][0]<.0002
    # Three representations use the same rotation and units as their GPU counterparts.
    for arch in ['mlp','stack','tiny']:
        m=dict(np.load('cmp-'+arch+'-best.npz'))
        train.ARCH=arch
        net=train.net("cpu")
        net.load_state_dict({k:t.from_numpy(v) for k,v in m.items()})
        h=g.normal(size=(128,36,36)).astype('f')
        xt=h[:,0] if arch=='mlp' else h[:,list(st.LAGS)].reshape(128,-1)
        a=net(t.from_numpy(xt)).detach().numpy()[:,:6]
        err=float(np.abs(np.array([infer(m,v) for v in h])-a).max())
        report[arch+'_cpu_export_max_error']=err
        assert err<2e-5
    s=Fast(1024,'cpu')
    initial=s.body.numpy().copy()
    report['initial_vxy_max']=float(np.linalg.norm(initial[:,3:5],axis=1).max())
    report['initial_xy_max']=float(np.linalg.norm(initial[:,:2],axis=1).max())
    assert report['initial_vxy_max']<=.135 and report['initial_xy_max']<=.024
    assert s.params[:,0].min()>=.75 and s.params[:,0].max()<=.98
    # No early appearance of an observation, no action memory on episode reset.
    for i in range(3):
        x,*_=s.step(t.zeros((1024,6)))
        assert not x[:,:12].any()
    s.tick.fill_(624.)
    x,_,done,*_=s.step(t.ones((1024,6)))
    assert done.all() and t.equal(x,s.empty) and (s.history[:,:,4]==100.).all()
    assert not s.arm.planv.any() and (s.arm.queue[:,:,6]==100.).all()
    report['reset_cases']=1024
    print(report)
    json.dump(report,open('checks.json','w'),indent=2)
if __name__=='__main__':check()
