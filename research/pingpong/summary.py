from zone import *
from collision import test
def summarize():
    p,q,r,off=selected()
    data=np.load('grid.npz')
    g=np.load('gridg.npz')['g']
    b=np.load('grid_blade.npy')
    k=data['k']&(g>=.01).all(-1)&(b>=[.01,.005]).all(-1)
    edges=json.load(open('edges.json'))
    au=np.genfromtxt('audit.csv',delimiter=',',skip_header=1)
    s=next(x for x in M['world'] if x['name']=='working_surface')
    normal=frame(s)[:3,2]
    out=dict(upper_rubber_center_m=p.tolist(),tcp_m=fk(q,tcp)[0][0].tolist(),height_above_working_surface_m=float(((p-s['p'])@normal-.5*s['size'][2])/normal[2]),joint_deg=np.degrees(q).tolist(),tool_offset_m=off.tolist(),center_blade_stand_arm_ball_visibility_m=test(q,4,True),grid=dict(total=len(k),passed=int(k.sum()),guard_min_m=g.min(0).tolist(),bat_min_m=b.min(0).tolist(),linear_speed_min_m_s=data['s'][:,:2].min(0).tolist()),segments=sum(edges[name].get('',0) for name in ['x','y','z','tilt']),per_direction_order=['-X','-Y','-Z','+X','+Y','+Z'],reach_cm=(np.array(edges['reach'][:6])*.5).tolist(),old_reach_cm=(np.array(edges['reachold'][:6])*.5).tolist(),xy_z_speed_m_s=score(q[None],fk(q,off)[2])[0,:2].tolist(),old_xy_z_speed_m_s=score(old[None],fk(old,tcp)[2])[0,:2].tolist(),motion_max=au[:,2:].max(0).tolist(),old_limit_joint_exceeded=int((au[:,2]>np.pi/18).sum()),old_limit_tcp_exceeded=int((au[:,4]>.1).sum()))
    print(json.dumps(out,indent=2))
    json.dump(out,open('summary.json','w'),indent=2)
if __name__=='__main__':summarize()
