"""One-factor removals at an identical nominal setting. Simulation only."""
import limits,sys
keys={
 'same_e':(1,1,1,1),
 'speed_only':(1.5,1,1,1),
 'joint_only':(1,1,1,1.5),
 'no_speed':(1,1.5,1.5,1.5),
 'no_rise':(1.5,1,1.5,1.5),
 'no_slope':(1.5,1.5,1,1.5),
 'no_joint':(1.5,1.5,1.5,1),
 'both_acc':(1,1.5,1,1.5),
 'scale_120':(1.2,1.2,1.2,1.2),
 'scale_130':(1.3,1.3,1.3,1.3),
 'scale_140':(1.4,1.4,1.4,1.4),
 'all':(1.5,1.5,1.5,1.5),
}
limits.cases.update({name:(*v,.78,False,False) for name,v in keys.items()})
limits.run(sys.argv[1],sys.argv[2],.729077112667473,list(keys))
