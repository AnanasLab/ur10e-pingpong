from zone import *
def dataset():
    p,q,r,off=selected()
    # Entire reference cube on a 5 cm lattice at neutral and eight tilts.
    t=np.array(list(itertools.product(np.arange(-4,5),repeat=3)))*.05
    rot=probes()[1][:9]
    W,S,K=points(p+np.tile(t,(9,1)),(rot@r).repeat(len(t),0),q,off)
    print('grid',len(K),K.sum(),S.min(0),flush=True)
    Q,ok,A=reach(q,off);Q0,k0,A0=reach(old,tcp)
    np.savez('grid.npz',q=W,k=K,s=S,oldq=np.empty((0,6)))
    np.savez('rays.npz',q=Q,k=ok,s=A,oldq=Q0,oldk=k0,olds=A0)
    print('selected',p,np.degrees(q),'offset',off,'J',score(q[None],fk(q,off)[2]))
    print('old',score(old[None],fk(old,tcp)[2]))
if __name__=='__main__':dataset()
