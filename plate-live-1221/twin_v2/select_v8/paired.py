from projection import *
w=Path('twin_v2/select_v8')
files=sorted(w.glob("s_*.npz"))
a=np.vstack([np.load(f)['vision'][1:] for f in files])
p=project(a[:,1:4],1)-[64,0]
r=.02*CAMS[1]['K'][0][0]/((a[:,1:4]-np.array(CAMS[1]['T'])[:3,3])@np.array(CAMS[1]['T'])[:3,2])
valid=np.minimum(p,320-p).min(1)>=r+1.5
print(len(files),len(a),sum(valid))
for b in [np.vstack([np.load(f)['base_boxes'][1:] for f in files]),a[:,10:15]]:
 e=np.linalg.norm(b[:,:2]-.5-p,axis=1);m=(b[:,4]>=.25)&valid
 print(sum(m&(e<r)),sum(m&(e>=r)),np.percentile(e[m],[50,95,99]))
print('3D')
for d in ['rgb_v8','select_v8']:
 v=np.vstack([np.load(w.parent/d/f.name)['vision'][1:] for f in files]);e=np.linalg.norm(v[:,21:24]-v[:,1:4],axis=1)*1000
 print(d,len(v),np.isfinite(e).sum(),np.nanpercentile(e,[50,95,99]),sum(e>100))

