from guard import *
f=np.load(sys.argv[1]+'.npz')
q=f['q'];v=test(q.reshape(-1,6),180).reshape(*q.shape[:-1],2)
if 'oldq' in f and f['oldq'].size:
    oq=f['oldq'];old=test(oq.reshape(-1,6),226).reshape(*oq.shape[:-1],2)
else:old=[]
np.savez(sys.argv[1]+'g.npz',g=v,old=old)
print(v.reshape(-1,2).min(0));g.close()
