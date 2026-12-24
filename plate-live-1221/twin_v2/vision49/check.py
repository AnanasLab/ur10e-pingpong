from projection import *
from sorbonne.model import fk,last,cameras
w=Path('twin_v2/vision49')
poses=json.load(open(w.parent/'grip49/poses.json'))
for file in sorted(w.glob('s*.npz')):
 a=np.load(file);vs=a['vision'];print(file.stem,int(a['n']),len(vs))
 for j in range(3):
  b=vs[:,5+j*5:10+j*5]
  uv=[]
  for r in vs:
   if not j:CAMS[0]['T']=cameras(last(fk(r[-6:],poses[file.stem]['pre'])))['wrist']
   uv.append(project(r[1:4],j)[0]-[[92,0],[64,0],[266,0]][j])
  uv=np.array(uv);ok=b[:,4]>=.25
  print(j,ok.sum(),uv[12],b[12], [round(np.median(np.linalg.norm((np.roll(uv,i,0)-b[:,:2]+.5)[ok],axis=1)),2) for i in range(-2,4)] if ok.any() else '-')
 break
