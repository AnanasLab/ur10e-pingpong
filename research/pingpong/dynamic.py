from guard import *
import json
a={}
for name in ['demo','loss','flat']:
    q=np.load(name+'.npz')['q'];x=np.c_[q,np.full(len(q),c.a_table[180])]
    vals=np.array([g.inspect(u,.5) for u in x])
    count=sum(bool(g.path(u,v)) for u,v in zip(x,x[1:]))
    speed=sum(not g.speed_ok(u,(v-u)/.004) for u,v in zip(x,x[1:]))
    a[name]=[len(x),count,speed,*vals.min(0)]
g.close()
print(a)
json.dump(a,open('dynamic.json','w'),indent=2)
