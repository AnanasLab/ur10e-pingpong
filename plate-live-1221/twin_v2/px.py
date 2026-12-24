src=open('twin_v2/check.py').read().split("  print(tag")[0]
import sys
if len(sys.argv)>1:src=src.replace('  next_t=0.', '''  push=r.filter.push
  r.filter.push=lambda rays,hit:push([rr for rr in rays if str(rr[1]) in sys.argv[1]],hit)
  next_t=0.''')
exec(src+"""
  if not len(fc):continue
  rr=np.load('twin_v2/'+tag+'.npz')['records']
  for lead in [.20,.15,.10]:
   for i,z in enumerate(rr[1:],1):
    ti,at=z[:2]
    choices=[row for row in r.forecasts if row[0]<=at-lead and row[0]>rr[i-1,1]]
    if not choices:print(tag,lead,i,'miss');continue
    tm,flight,stamp,cross,x1,y1,vx,vy,vz,speed=choices[-1]
    dxy=1000*(np.array([x1,y1])+np.array([vx,vy])*(at-cross)+FACE[:2]+SHIFT[:2]-z[2:4]-z[5:7]*(at-ti))
    uv=[[],[],[]]
    for row in det:
     if row[0]<tm:continue
     for j,box in enumerate(row[4:].reshape(3,5)):
      tau=row[j+1]+.056
      if not at-.065<=tau<=at-.012:continue
      uu=view(j,box)
      if uu is None or j==1 and np.linalg.norm(box[:2]-[262,126])<6:continue
      if j==0:wrist(tau)
      h=tau-cross
      pred=FACE+SHIFT+np.array([x1+vx*h,y1+vy*h,.02-speed*h-4.905*h*h])
      uv[j].append(np.linalg.norm(project(pred[None],j)[0]-uu))
    print(tag,lead,i,round(np.linalg.norm(dxy),1),*[round(np.median(v),2) if v else -1 for v in uv])
""")
