from pathlib import Path
import numpy as np,json
out=Path('telemetry_v3')
out.mkdir(exist_ok=True)
root=Path('../../../../../plate-live-1221')
traces=json.load(open('drives_live.json'))
drive=np.array(list(traces.values()))
lags=np.array(json.load(open(root/'plate_lag_v2.json'))['lag_seconds'])
allrows=[]
for i,tag in enumerate(traces):
 d=next((root/'logs').glob('real-179788'+tag+'*'))
 det=np.fromfile(d/'detections.bin').reshape(-1,19)
 a=np.load(d/'rally.npz');fc=a['forecasts'];epoch=float((d/'epoch.txt').read_text())
 sel=(det[:,0]-epoch>fc[0,0]-.35)&(det[:,0]-epoch<fc[-1,0])
 ages=1000*(det[sel,:1]-det[sel,1:4]+lags)
 print(tag,'ages ms p10/50/90',np.percentile(ages,[10,50,90],axis=0).round(2))
 allrows.append(ages)
lags=np.vstack(allrows)
np.save(out/'packet_ms.npy',lags)
(out/'packet.h').write_text('__constant__ float packet[%d][3]={'%len(lags)+','.join('{'+','.join('%.6ff'%v for v in x)+'}' for x in lags)+'};\n')
def patch(src,host=False):
 s=Path(src).read_text()
 s=s.replace('struct Packet {','#include "packet.h"\nstruct Packet {')
 s=s.replace(' c[5]*=2.f;', ''' // Identified from the plate runs; deterministic held-out drive on validation.
 if(test){c[42]=17.255824f;c[43]=.304191f;c[44]=.526555f;}
 else{int k=min(3,int(uni(r)*4));for(int j=0;j<3;j++)c[42+j]=C.drive[k][j];}
 c[5]*=2.f;''')
 i=s.index('  float stamp[3]')
 j=s.index('    const float*u=C.cam[j]',i)
 s=s[:i]+'''  float stamp[3],mean=0,ready=0;V O[3],dir[3];int count=0;
  auto ag=packet[min(%d,int(uni(r)*%d))];
  ready=end+.001f*fminf(ag[0],fminf(ag[1],ag[2]));
  for(int j=0;j<3;j++){
    float s=ready-.001f*ag[j];
    if(uni(r)<c[70+j])continue;
'''%(len(lags)-1,len(lags))+s[j:]
 i=s.index('  float lag=u<.1f?');j=s.index('  V dv={}',i)
 s=s[:i]+'  float lag=0.f; // detector already included in packet age\n'+s[j:]
 return s
for file in ['steady.cpp','sim.cu']:(out/file).write_text(patch(file))
for f in ['steadyenv.py','cudaenv.py']:
 s=Path(f).read_text().replace('[.1,-1.03,.15708]','[.1,-.98,.21208]')
 (out/f).write_text(s)
(out/'drives.json').write_text(json.dumps([dict(params=x.tolist()) for x in np.resize(drive,(13,3))]))
for f in ['steady.py','start.npz','snapshot.npz','best.npz','stroke.py','architecture.py','val.npy','mounts.npy','contact.npy','actor_ms.npy','K60.json','test_cases.npy']:
 (out/f).write_bytes(Path(f).read_bytes())

