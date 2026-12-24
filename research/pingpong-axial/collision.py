"""Convex checks on factory geometry, commercial blade approximated by a 152 x 158 x 12 mm slab."""
from pose import *
from scipy.spatial import ConvexHull
import fcl
def obj(g,t):return fcl.CollisionObject(g,fcl.Transform(t[:3,:3].copy(),t[:3,3].copy()))
def convex(v):
    v=np.ascontiguousarray(v,float)
    h=ConvexHull(v)
    i=h.simplices.copy();a,b,c=v[i].transpose(1,0,2)
    flip=(np.cross(b-a,c-a)*h.equations[:,:3]).sum(1)<0
    i[flip]=i[flip,::-1]
    return fcl.Convex(v,len(i),np.c_[np.full(len(i),3),i].astype('int32').ravel())
def shape(o):return fcl.Box(*o['size']) if 'size' in o else convex(o['vertices'])
def dist(a,b):return float(fcl.distance(a,b,fcl.DistanceRequest(),fcl.DistanceResult()))
world=[(a['name'],obj(shape(a),frame(a))) for a in M['world']]
links=[(a['name'],a['body'],shape(a),frame(a)) for a in M['attachments']]
def bodies(q):
    f=frames(q)
    return [(n,obj(g,f[p]@a)) for n,p,g,a in links],f['tool0']
def gear(m):
    # width, forward and up (right-handed tool coordinates)
    r,p=objframe(m)
    base=T(r,p)
    a=np.arange(48)*np.pi/24
    v=np.array([[.076*np.cos(i),.135+.079*np.sin(i),z] for z in [-.006,.006] for i in a])
    return [('blade',convex(v),base),('handle',fcl.Box(.029250667,.112,.023),base@T(v=[0,.006,0]))]
gears=[gear(m) for m in range(6)]
def test(q,m,view=False,show=False):
    parts,f=bodies(q)
    pieces=[(n,obj(x,f@y)) for n,x,y in gears[m]]
    ds=min((dist(x,o),k,n) for k,x in pieces for n,o in world)
    da=min((dist(x,o),k,n) for k,x in pieces for n,o in parts if not(k=='handle' and n.endswith('finger_pad')))
    if show:print('nearest',ds,da)
    if not view:return [ds[0],da[0]]
    center=f[:3,:3]@config(m,[0])[1]+f[:3,3]
    ball=obj(fcl.Capsule(.020,.18),T(v=center+[0,0,.110]))
    b=min((dist(ball,o),n) for n,o in parts+world)
    vis=[]
    for name in ['left','right']:
        a=np.array(cams[name]['T'])[:3,3]
        for h in [.024,.09,.16]:
            p=center+[0,0,h];v=a-p
            z=v/np.linalg.norm(v);x=np.cross(z,up);x/=np.linalg.norm(x)
            eye=obj(fcl.Capsule(.003,np.linalg.norm(v)-.080),T(np.stack((x,np.cross(z,x),z),axis=1),(p+a-.08*z)/2))
            vis.append(min(dist(eye,o) for n,o in parts+pieces))
    if show:print(b,np.round(vis,3))
    return [ds[0],da[0],b[0],min(vis)]
if __name__=='__main__':
    data=np.load('shortlist.npz')
    t=data['table']
    for m in range(6):
        a=t[t[:,-1]==m];z=a[a[:,-2].argmax()]
        print('mode',m,z[:4]);test(z[4:10],m,True,True)
