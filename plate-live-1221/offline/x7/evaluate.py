from cv import *
B={tag:build(A[A[:,0]!=tag]) for tag in set(A[:,0])}
frozen=np.load('x7_coeff.npy')
rows=[]
for f in sorted(Path('res').glob('real*.npz')):
 tag=int(f.name[5:15]);r=np.load(f)['z']
 for lead in [50,100,150,200,250,300]:
  for a in data[lead][data[lead][:,0]==tag]:
   _,at,y,x,w=a[:5]
   sub=r[r[:,0]<=at-lead*.001]
   if not len(sub): print('missing',tag,at);continue
   z=sub[-1]
   m=np.r_[tag,at,y,z[4],w,z[3]-at,z[3]-z[2],z[2]-z[1],z[3]-z[0],z[6],z[11:]][None]
   cal=z[4]+apply(m,B[tag])[0]
   assert abs(z[4]+apply(m,frozen)[0]-z[9])<1e-8
   rows.append([tag,at,lead,y,w,x,z[4],cal,z[9]])
a=np.array(rows)
for lead in [50,100,150,200,250,300]:
 q=a[a[:,2]==lead]
 print(lead,stats(q[:,5]-q[:,3]),stats(q[:,7]-q[:,3]))
 if lead==150:
  print('gate',stats(q[:,6]-q[:,3]))
  print('deployed',stats(q[:,8]-q[:,3]))
  h=q[q[:,0]>=1797964889]
  print('held',stats(h[:,5]-h[:,3]),stats(h[:,8]-h[:,3]))
  w=q[np.isfinite(q[:,4])]
  print('wrist',stats(w[:,5]-w[:,4]),stats(w[:,7]-w[:,4]))
  print('worst',q[np.argsort(-abs(q[:,7]-q[:,3]))[:4],:][:,[0,1,3,5,6,7]])
  print('files',sum(np.median(abs(g[:,5]-g[:,3]))>np.median(abs(g[:,7]-g[:,3])) for g in [q[q[:,0]==tag] for tag in set(q[:,0])]),len(set(q[:,0])))
  print(q[q[:,0]==1797966039][-1])
np.savetxt('comparison.csv',a,fmt=['%d','%.6f','%d']+['%.6f']*6,delimiter=',',header='series_prefix,t_s,lead_ms,reference_m,wrist_m,baseline_m,ray_gate_m,leave_series_out_m,frozen_m',comments='')

