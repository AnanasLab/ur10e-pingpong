src=open('twin_v2/check.py').read().split("  print(tag")[0]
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
    print(tag,lead,i,flight,dxy.round(1),[round(vx,2),round(vy,2)],z[5:7].round(2),round((cross-at)*1000),round((at-tm)*1000))
""")
