from pose import *
d=np.load('search.npz')
u=d['sites'];s=d['s'];q=d['q']
h=np.load('searchg.npz')['g']
k=d['k']&(h>=.012).all(2)
f=np.minimum.reduce([s[:,-1,0]/.29,s[:,-1,1]/.4,s[:,-1,2]/.4])+.6*np.min(s[:,:,:3]/[.20,.24,.23],axis=(1,2))-.4*np.linalg.norm(u[:,:3]-[0,-.83,.40],axis=1)-.001*abs(u[:,3])+.25*np.clip(h[:,:,0].min(1)/.1,0,1)
if __name__=='__main__':
    print('ok',k.all(1).sum(),(k.sum(1)>=14).sum())
    for i in np.argsort(-(k.sum(1)*4+f))[:9]:
        print(i,k[i].sum(),u[i,:4].round(2),np.degrees(u[i,4:]).round(1),s[i,-1,:3].round(3),s[i,:,:3].min(0).round(3),h[i].min(0).round(3))
