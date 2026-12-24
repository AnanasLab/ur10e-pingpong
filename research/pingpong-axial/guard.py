import numpy as np,sys
from sorbonne_control import control as c
g=c.Guard()
def test(qs,pre=180):
    x=np.c_[qs,np.full(len(qs),c.a_table[pre])]
    return np.array([g.inspect(a,.5) for a in x])
if __name__=='__main__':
    data=np.load('shortlist.npz')
    q=data['qs']
    f=test(q.reshape(-1,6)).reshape(*q.shape[:2],2)
    T=data['table']
    OK=(f[:,:,0].min(1)>.035)&(f[:,:,1].min(1)>.012)
    np.save('guard.npy',f)
    for m in range(6):
        tab=T[(T[:,-1]==m)&OK];print('mode',m,len(tab))
        for a in tab[(-tab[:,-2]).argsort()[:2]]:print(a[:4],np.degrees(a[4:10]).round(1),a[11:17].round(2),a[17:23].round(2),round(a[-2],2))
    g.close()
