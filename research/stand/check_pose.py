"""Audit recorded telemetry only, with no connection to the robot."""
from pathlib import Path
import numpy as np
import json
base=Path(__file__).parent
records=[json.loads(line) for line in (base/'pose.jsonl').read_text().splitlines()]
a,b=records[0],records[-1]
assert (a['event'],b['event'])==('initial','finished')
assert b['normal'] and not b['running'] and max(abs(i) for i in b['v'])<.001
assert (b['jaw']['PRE'],b['jaw']['POS'],b['jaw']['FLT'],b['jaw']['OBJ'])==(226,226,0,3)
stop=[x for x in records if x['event']=='settled']
assert [x['segment'] for x in stop]==list(range(1,21))
assert all(max(abs(i) for i in x['v'])<.001 and not x['running'] and x['normal'] for x in stop)
a1=[x for x in records if x['event']=='telemetry']
assert all(r['normal'] for r in a1)
t=np.array([v['us'] for v in a1]);tcp=np.array([v['tcp'] for v in a1])[:,:3]
print('segments',len(stop),'telemetry samples',len(t),'duration s',b['time']-a['time'])
print('max TCP interval speed (mm/s)',np.max(np.linalg.norm(np.diff(tcp,axis=0),axis=1)/(np.diff(t)*1.e-6))*1000)
print('max sampled joint speed (rad/s)',np.max(np.abs([x['v'] for x in a1])))
goal=np.array([-.16186048,-.86037936,.4473417])
err=1000*np.linalg.norm(np.array(b['tcp'][:3])-goal)
assert err<.1
print('TCP (mm)',np.round(np.array(b['tcp'][:3])*1000,4),'error from command (mm)',err)
print('joints (deg)',np.round(np.degrees(b['q']),4))
for f in ['empty','held']:
    path=base/(f+'.csv')
    if not path.exists():continue
    s=np.loadtxt(path,delimiter=',',skiprows=1)
    good=(s[:,6]>=100)&np.isfinite(s[:,4:6]).all(1)
    print(f,len(s), 'frames, fps',(len(s)-1)*1000/(s[-1,1]-s[0,1]),'counter gaps',s[-1,2]-s[0,2]+1-len(s))
    print('contour support min/median/max',np.percentile(s[:,6],[0,50,100]),'passing 100 points',good.sum())
    print('first 12-frame track ends at',next((i for i in range(11,len(s)) if all(good[i-11:i+1])),None))
    if f=='empty':assert not good.any()
