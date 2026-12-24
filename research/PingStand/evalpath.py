from pathcheck import *
p=Planner()
report(p,[home,goal],2)
for q in np.linspace(home,goal,11):
 f=poses(feedback(q,2)); print("tcp",np.round(f["tcp"][:3,3]*1000), "wrist",np.round(f['wrist_2_link'][:3,3]*1000))
p.close()
