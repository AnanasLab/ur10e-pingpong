from experiment import *
# Geometric vertical limits at the centre line using true mode-dependent intrinsics.
# Full circular contour approximated by the tangent cone on the known 40 mm sphere.
from score import save
def run():
    T=dict(np.load('rays/0-0.npz'))['T']
    out=[]
    for j in (1,2):
        for size in [(640,480),(848,480),(1280,800)]:
            K,d=lens(j,size)
            for angle in [0,12,20]:
                t=np.radians(angle);u=np.sin(t);c=np.cos(t)
                R=T[j,:3,:3]@np.array([[1,0,0],[0,c,-u],[0,u,c]])
                h=np.arange(801)*.001
                x=np.einsum('ij,jk->ik',np.c_[h*0,h*0,h+.02]-T[j,:3,3],R)
                n=np.linalg.norm(x,axis=1);a=x/n[:,None]
                r=np.cross(a,np.array([0,1,0]));r/=np.linalg.norm(r,axis=1)[:,None]
                s=np.cross(r,a)
                phi=(np.arange(48)*np.pi/24)[None,:,None]
                v=a[:,None]+(r[:,None]*np.cos(phi)+s[:,None]*np.sin(phi))*(.02/np.sqrt(n*n-.02**2))[:,None,None]
                uv=cv.projectPoints(v.reshape(-1,3),np.zeros(3),np.zeros(3),K,d)[0].reshape(len(h),-1,2)
                inside=np.all((uv>=0)&(uv<size),axis=(1,2))
                out.append(dict(j=j,size=str(size),pitch=angle,first_cm=round(100*h[inside][0],1),last_cm=round(100*h[inside][-1],1)))
    save('viewport.csv',out)
if __name__=='__main__':run()
