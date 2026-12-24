"""Compare bare paddles in a normal, central drop. SI except mesh dimensions in mm.
Trilinear bricks, lumped mass, selectively integrated shear, clamped neck.
Frequency-shifted Krylov projection of the force/deflection at each contact.
These are sensitivity calculations, not measurements of prints.
"""
import numpy as np, time, json, sys
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.linalg import eigh, expm
from scipy.optimize import brentq
from functools import lru_cache
from itertools import product
from pathlib import Path

@lru_cache(None)
def brick(dx,dy,dz,nu):
    size=np.array([dx,dy,dz])*1.e-3
    corners=np.array(list(product([-1.,1.],repeat=3)))
    D=np.full((3,3),nu/((1.+nu)*(1.-2*nu)))+np.eye(3)/(1+nu)
    G=.5/(1+nu)
    def deriv(p,j):
        a,b=(j+1)%3,(j+2)%3
        return corners[:,j]*(1+corners[:,a]*p[a])*(1+corners[:,b]*p[b])/(4*size[j])
    K=np.zeros((24,24))
    for p in corners/np.sqrt(3):
        B=np.zeros((3,24))
        for j in range(3): B[j,j::3]=deriv(p,j)
        K+=B.T@D@B
        # Evaluate each shear mainly on the centre line normal to its plane.
        for j in range(3):
            a,b=(j+1)%3,(j+2)%3
            for part,q in ((.02,p),(.98,p*np.eye(3)[j])):
                d=np.zeros(24)
                d[a::3]=deriv(q,b)
                d[b::3]=deriv(q,a)
                K+=G*part*np.outer(d,d)
    return K*np.prod(size)/8

def mesh(face,web,back,clamp=110,res=3,nu=.34,spacing=20,width=1.6):
    def grid(lo,hi,extras):
        joints=np.arange(-8,8)*spacing
        knots=sorted(set([lo,hi,*extras,*[v for c in joints for v in (c-width/2,c+width/2) if lo<v<hi]]))
        return np.r_[np.concatenate([np.linspace(a,b,max(1,int(np.ceil((b-a)*res/spacing))),endpoint=False)
                                    for a,b in zip(knots,knots[1:])]),hi]
    X=grid(-clamp,75,[-75]); Y=grid(-75,75,[-15,15])
    Z=np.unique(np.concatenate([np.linspace(a,a+w,n+1) for a,w,n in
        [(0,face,2 if face<4 else 4),(face,web,max(3,res)),(face+web,back,2)]]))
    xyz=np.stack(np.meshgrid(X,Y,Z,indexing='ij'),axis=-1)
    centers=(xyz[1:,1:,1:]+xyz[:-1,:-1,:-1])/2
    x,y,z=centers.transpose(3,0,1,2)
    def rib(v): return abs(v-np.rint(v/spacing)*spacing)<width/2
    head=(x*x+y*y<=75**2)
    neck=(x<0)&(abs(y)<15)&~head
    present=neck|(head&((z<face)|(z>face+web)|rib(x)|rib(y)))
    ijk=np.argwhere(present)
    corners=ijk[:,None,:]+np.array(list(product([0,1],repeat=3)))[None,:,:]
    nodes,idx=np.unique(np.ravel_multi_index(tuple(corners.transpose(2,0,1)),xyz.shape[:3]),return_inverse=True)
    idx=idx.reshape(-1,8)
    coords=xyz.reshape(-1,3)[nodes]
    lengths=np.round(coords[idx[:,-1]]-coords[idx[:,0]],6)
    vol=np.prod(lengths,axis=1)*1e-9
    mass=np.bincount(idx.ravel(),weights=np.repeat(vol/8,8))
    mats,t=np.unique(lengths,axis=0,return_inverse=True)
    matrices=np.array([brick(*p,nu) for p in mats])
    dofs=(3*idx[:,:,None]+np.arange(3)).reshape(-1,24).astype('i')
    I=np.repeat(dofs,24,axis=1).ravel()
    J=np.tile(dofs,(1,24)).ravel()
    K=coo_matrix((matrices[t.ravel()].ravel(),(I,J)),shape=(len(nodes)*3,)*2).tocsc()
    free=coords[:,0]>-clamp+.01
    active=np.repeat(free,3)
    return coords[free],np.repeat(mass[free],3),K[active][:,active],float(mass.sum()),float(vol[head[present]].sum())

def reduced(fac,K,mass,contact,n=28):
    # M-normalized subspace. Preserve direct impulse and dynamic compliance.
    V=np.zeros((len(mass),n))
    b=contact/np.sqrt(mass)
    v=b
    for j in range(n):
        basis=V[:,:j]
        if j:
            for _ in range(2):
                v=v-np.einsum("ij,j->i",basis,np.einsum("ij,i->j",basis,v))
        V[:,j]=v/np.linalg.norm(v)
        v=fac.solve(V[:,j])
    d,S=eigh(np.einsum("ij,ik->jk",V,K@V))
    weights=S.T@np.einsum("ij,i->j",V,b)
    assert d.min()>0 and np.all(np.isfinite(weights))
    return np.sqrt(d),weights

def impact(omega,gamma,tc=.00070,e0=.94,loss=.015):
    # Contact spring plus dashpot. Choose losses and stiffness for the specified
    # flat rigid rebound and time to zero force. Initial relative speed 1 m/s.
    m=.0027
    z=brentq(lambda z: np.exp(-2*np.arccos(z)*z/np.sqrt(1-z*z))-e0,0,.3)
    w=2*np.arccos(z)/(tc*np.sqrt(1-z*z))
    c,k=2*m*w*z,m*w*w
    f=np.r_[1/np.sqrt(m),-gamma]
    D=np.diag(np.r_[0,2*loss*omega])+c*np.outer(f,f)
    S=np.diag(np.r_[0,omega**2])+k*np.outer(f,f)
    n=len(f)
    A=np.block([[np.zeros((n,n)),np.eye(n)],[-S,-D]])
    state=np.zeros(2*n);state[n]=np.sqrt(m)
    step=tc/250
    P=expm(step*A)
    F=np.r_[k*f,c*f]
    for j in range(750):
        nxt=np.einsum("ij,j->i",P,state)
        if F@nxt<=0:
            alpha=F@state/(F@(state-nxt))
            return float(-((1-alpha)*state[n]+alpha*nxt[n])/np.sqrt(m))
        state=nxt
    raise ValueError('no separation')

def run(label,face,web,back,E=2.75,rho=1240,clamp=110,res=3,points=((0,0),(10,10),(40,0),(-40,0),(0,40)),**kw):
    start=time.time()
    nodes,m,K,vol,head=mesh(face,web,back,clamp,res,**kw)
    m=m*rho
    L=diags(1/np.sqrt(m))
    K=(E*1e9*L@K@L).tocsc()
    fac=splu(K+diags(np.full(len(m),(2*np.pi*1200)**2)),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0)
    rows=[]
    for x,y in points:
        # Distribute pressure over nodes around the ball centre.
        contact=np.zeros_like(m)
        r2=(nodes[:,0]-x)**2+(nodes[:,1]-y)**2
        contact[2::3]=(nodes[:,2]==0)*np.exp(-r2/(2*2.8**2))*m[2::3]
        contact/=contact.sum()
        w,b=reduced(fac,K,m,contact)
        base=impact(w,b)
        checks=[impact(w*np.sqrt(Ei/E),b,tc,er,l) for Ei in ([2.1,3.] if rho==1240 else [E]) for tc in [.00055,.00085] for er in [.91,.96] for l in [.01,.04]]
        rows.append(dict(x=x,y=y,e=base,low=min(checks),high=max(checks),f1=w[0]/(2*np.pi)))
    out=dict(label=label,face=face,web=web,back=back,clamp=clamp,E=E,density=rho,mesh=res,
             head_g=round(head*rho*1000,1),free_g=round(vol*rho*1000,1),rows=rows)
    print(label,'dof',len(m),'mass',out['head_g'],out['free_g'],'f1',round(rows[0]['f1']),np.round([[p[k] for k in ['e','low','high']] for p in rows],3).tolist(),round(time.time()-start,2),'s',flush=True)
    return out

if __name__=='__main__':
    print('rigid',impact(np.zeros(0),np.zeros(0)))
    jobs={'wood':(9,0,0,5.26,440),'flat':(3,0,0),'open':(2.4,10,0),'closed':(2.4,10,1.6),'light':(1.6,8,1.2),'deep':(2.4,15,1.6)}
    for key in (sys.argv[1:] or list(jobs)):
        result=run(key,*jobs[key])
        Path(key+'.json').write_text(json.dumps(result,indent=2))
