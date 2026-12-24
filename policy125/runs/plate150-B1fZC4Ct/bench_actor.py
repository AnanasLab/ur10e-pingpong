from time import perf_counter
import numpy as np, torch,train
torch.set_num_threads(1)
train.ARCH='tiny'
m=train.net('cpu')
weights=np.load('j9u64.npz')
print(weights.files[:4])
m.load_state_dict({k:torch.tensor(weights[k]) for k in m.state_dict()})
m.eval()
x=torch.randn(1,train.WIDTH*len(train.LAGS))
with torch.inference_mode():
    times=[]
    for i in range(1200):
        start=perf_counter();m(x);times.append(1e3*(perf_counter()-start))
np.save('actor_ms.npy',times[200:])
print(np.percentile(times[200:],[10,50,90]))
