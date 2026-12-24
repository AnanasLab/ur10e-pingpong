from guard import *
q=np.load('travel.npz')['q']
x=np.c_[q,np.full(len(q),c.a_table[180])]
print('sweep',test(q).min(0),sum(bool(g.path(s,t)) for s,t in zip(x,x[1:])))
g.close()
