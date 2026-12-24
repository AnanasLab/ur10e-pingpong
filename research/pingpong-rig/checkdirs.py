from guard import *
import json
d=np.load('dirs.npz');q=d['q']
b=d['b'];k=d['k']&(b>=[.01,.005]).all(-1)
qs=q.reshape(-1,6);h=test(qs).reshape(*k.shape,2);k&=(h>=.01).all(-1)
for i,row in enumerate(q):
    prev=d['q0']
    for j,curr in enumerate(row):
        if not k[i,j] or np.max(abs(prev-curr))>.20 or g.path(np.r_[prev,c.a_table[180]],np.r_[curr,c.a_table[180]]):
            k[i,j:]=False;break
        prev=curr
print(k.sum(0));print(d['a'][np.argmin(k.sum(1))])
np.savez('dir_valid.npz',h=h,k=k)
g.close()
