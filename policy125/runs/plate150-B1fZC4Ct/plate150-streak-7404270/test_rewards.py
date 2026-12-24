"""Cross-check every binary ten-apex pattern, knots, plateaus, weights and terminal discounts."""
from cudaenv import *
import itertools,hashlib
lib,_=settings()
fn=lib.probe_apex
fn.argtypes=[ct.c_float,ct.c_float,ct.c_int,ct.c_int];fn.restype=ct.c_float
text=Path('roll_streak.py').read_text()
exec(text[text.index('def score_height'):text.index('def rollout(')])
def gpu(a):
    return fn(a[-1],a[-2] if len(a)>1 else 0.,len(a)-1,sum(z>=.25 for z in a[:-1]))
knots=[0,.10,.20,.25,.30,.35,.40,.50,.70,1.]
np.testing.assert_allclose([gpu([h]) for h in knots],[0,.5,2,5,6,6.5,6.8,7,7,7],atol=2e-6)
for height in np.arange(1001)/1000:
    for pre in ([],[.17],[.32],[.27]*9,[.27]*2+[.23]+[.34]*6):
        a=pre+[height]
        assert abs(apex_reward(a)-gpu(a))<4e-6
for bits in itertools.product((False,True),repeat=10):
    seq=[.25 if b else .20 for b in bits]
    r=sum(gpu(seq[:i+1]) for i in range(10))
    ref=sum(5 if b else 2 for b in bits)+2*sum(u and v for u,v in zip(bits,bits[1:]))+10*all(bits)
    assert r==ref and sum(apex_reward(seq[:i+1]) for i in range(10))==ref
print('1024 sequences, 5005 heights, ten at 25/30/50',*[sum(gpu([h]*k) for k in range(1,11)) for h in (.25,.30,.5)])
z=t.load('parents/best.pt',map_location='cpu',weights_only=True)
assert z['step']==600 and hashlib.sha256(Path('parents/best.pt').read_bytes()).hexdigest()==json.load(open('selected.json'))['sha256']
net=network('start.npz')
assert all(t.equal(p.cpu(),z['model'][k]) for k,p in net.state_dict().items())
code=Path('train_cuda.py').read_text()
assert '.997' not in code and 'continuing=1-TR[i,:,3]' in code and 'continuing*(v+.985*g)' in code
print('parent',z['step'],'all tensors match')
v=validate(lib,net,'initial100')
h=np.load('initial100.validation.npz')['heights']
ref=np.load('baseline100.npz')['heights']
np.testing.assert_array_equal(h,ref)
assert v['ten_ge25']==int((ref.min(1)>=.25).sum())
print('all 100 reference CUDA trajectories match')

