src=open('analysis/plate_repeat.py').read().replace(' results=[]',' results=[];mounts=[]').replace('  if res:results', '''  if res:mounts.append(attach(qt(ti),res[0],res[1]))
  if res:results''').replace(' z=np.array(results)', ''' z=np.array(results)
 center=np.median([row[0] for row in mounts],axis=0)
 rot=Rotation.from_rotvec(np.median(Rotation.from_matrix([row[1]@B.T for row in mounts]).as_rotvec(),0)).as_matrix()@B
 np.savez('twin_v2/mount'+tag+'.npz',off=center,B=rot)''')
exec(src)
