from plate import *
import real,json
base=Path('twin_v2/griptest')
out=Path('twin_v2/grip49')
pivot=np.array([0,.051395,-.02508])
geom=json.load(open(base/'offset.json'))
items={}
for line in (base/'shift.jsonl').read_text().splitlines():
 r=json.loads(line);name=r['name']; ang=r['angle'];axis=r['axis']
 assert not geom[name[2:]]['hit']
 R=Rotation.from_rotvec(np.deg2rad(ang)*np.array(dict(X=[1,0,0],Y=[0,1,0],D=[.70710678,.70710678,0],E=[.70710678,-.70710678,0])[axis])).as_matrix()
 H=np.eye(4);H[:3,:3]=R;H[:3,3]=FACE+[0,-.010,0]+pivot-R@pivot
 M=np.linalg.inv(real.tool(Q))@H
 x=np.load(base/name/'1/sim/mount.npz')
 q=real.solve(Q,attach(x['q'],x['x'],x['R']))
 W=real.tool(q)@M
 assert np.isclose(real.tilt(W[:3,:3]),r['sim']) and np.allclose((W[:3,3]-FACE-SHIFT)*1000,r['simxyz'])
 items[name]=dict(q=q.tolist(),off=M[:3,3].tolist(),B=M[:3,:3].tolist(),pre=float(ctrl.pre(ctrl.target(Q,r['gap']*.001)[6])),tilt=r['sim'],delta=r['simxyz'],area=geom[name[2:]]['area'])
assert len(items)==49
(out/'poses.json').write_text(json.dumps(items))
p=Path('twin_v2/long100/test.py')
s=p.read_text()
s=s[:s.index('  q0=np.load')]+"""  q0=np.array(info['q']);pre=info['pre']
  off=np.array(info['off']);B=np.array(info['B'])
  W=last(fk(q0,pre))['tool0']
  assert np.allclose(1000*(W[:3,3]+W[:3,:3]@off-origin),info['delta'])
  a=np.load(root/(tag+'.npz'))
"""+s[s.index('  omega=np.array'):]
s=s.replace("  out=root/'long100'/f'{ms}-{tag}'","  out=work/name").replace('len(heights)>=100:', 'len(heights)>=10:').replace('  idx=init(x,vel,q0)','  incoming0=np.r_[x,vel,omega];idx=init(x,vel,q0)')
s=s[:s.index('  old=np.load')]+"""  n=0
  for hit,height in zip(hits[1:],heights):
   if max(abs(hit[1]),abs(hit[2]))>.075:break
   n+=1
  np.savez(out.with_suffix('.npz'),rec=record,hits=hits,h=heights,n=n,obs=obs_count,decisions=decisions,incoming=incoming0)
  print('RESULT',name,n,decisions,np.round(np.array(heights)*100,1),flush=True)
 work=root/'grip49'
 cases=json.load(open(work/'poses.json'))
 ms=80
 for index,(name,info) in enumerate(cases.items()):
  if index%4==int(os.environ['WORKER']) and not (work/(name+'.npz')).exists():
   run('6352','final',(17.033,.693,.145))
 sim.close()
 print('DONE',flush=True)
except Exception:traceback.print_exc()
finally:app.close()
"""
(out/'test.py').write_text(s)
