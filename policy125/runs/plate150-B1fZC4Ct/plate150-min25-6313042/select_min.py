"""Compare archived direct-joint policies on the same 400 validation starts. Holdout is separate."""
from cudaenv import *
import hashlib
lib,fit=settings()
fn=lib.probe_apex
fn.argtypes=[ct.c_float,ct.c_float,ct.c_int];fn.restype=ct.c_float
for first in [0,1]:
 for prev in [0.,.20,.25,.4]:
    curve=np.array([fn(x/1000.,prev,first) for x in range(1001)])
    assert np.all(np.diff(curve[:251])>=-2e-6) and np.ptp(curve[250:])==0
    assert curve[249]<curve[250] and curve[100]<curve[200]<curve[250]
print("after 25 cm",[(x,round(fn(x/100.,.25,0),5)) for x in [0,10,20,23,24,25,30,40,50,100]])
w=World(lib,400,True)
net=JointTiny().cuda()
@t.no_grad()
def chunk():
    for _ in range(10):
        w.advance(net(w.x)[:,:6].contiguous())
w.reset(14445)
s=t.cuda.Stream()
s.wait_stream(t.cuda.current_stream())
with t.cuda.stream(s):chunk()
t.cuda.current_stream().wait_stream(s)
graph=t.cuda.CUDAGraph()
with t.cuda.graph(graph):chunk()
res=[]
for path in sorted(Path('parents').glob('*.pt')):
    z=t.load(path,map_location='cpu',weights_only=True)
    net.load_state_dict(z['model'],strict=True)
    w.reset(14445)
    for _ in range(70):graph.replay()
    a=w.stats.cpu().numpy();h=w.heights.cpu().numpy()
    assert np.isfinite(a).all() and (a[:,0]==1).all()
    result=report(a)
    old=int(((a[:,1]==10)&(h.min(1)>=.25)&(h.max(1)<=.35)).sum())
    assert result['ten_ge25']==int(((a[:,1]==10)&(h.min(1)>=.25)).sum())
    data=dict(source=path.name,parent_step=z['step'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),old_band=old,
              median_cm=float(np.median(h[h>0])*100),horizon_count=int((a[:,7]>=600).sum()),**result)
    res.append(data)
    if path.name=='best.pt':
        prev=np.load("previous.val.npz")['heights']
        print('previous height replay max error [m]',np.abs(h-prev).max())
    print(path.name,z['step'],result['ten_ge25'],result['ten'],old,round(result['moment'],3),round(data['median_cm'],1))
def rank(x):return x['ten_ge25'],x['ten'],x['good'],x['ret']
res.sort(key=rank,reverse=True)
Path('ranking.json').write_text(json.dumps(res,indent=2))
best=res[0]
p=Path('parents')/best['source']
weights=t.load(p,map_location='cpu',weights_only=True)['model']
np.savez('start.npz',**{k:v.numpy() for k,v in weights.items()})
replica=network('start.npz')
assert all(t.equal(v.cpu(),weights[k]) for k,v in replica.state_dict().items())
Path('selected.json').write_text(json.dumps(best,indent=2))
print('winner',best['source'],best['parent_step'],best['ten_ge25'])

