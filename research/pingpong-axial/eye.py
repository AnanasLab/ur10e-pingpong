from zone import *
import ctypes as ct, cv2 as cv
from scipy.spatial import ConvexHull
import sys
p,q,r,off=selected();r=r[0]
c0=np.array(cams['wrist']['T_parent_optical'])
C=r@c0[:3,:3];O=r@(c0[:3,3]-off)
f=frames(q)
rays=np.load('rays.npy').astype(float)
u=rays/np.linalg.norm(rays,axis=2,keepdims=True)
pixel=np.linalg.norm(np.cross(np.gradient(u,axis=1),np.gradient(u,axis=0)),axis=2)
def set_optics(aim):
    global C,directions
    C=r@c0[:3,:3]
    if aim:
        target=-O/np.linalg.norm(O)
        axis=np.cross(C[:,2],target)
        C=Rot.from_rotvec(axis/np.linalg.norm(axis)*np.arcsin(np.linalg.norm(axis))).as_matrix()@C
    directions=u@C.T
set_optics(False)
def sphere(b):
    a=b-O;dist=np.linalg.norm(a)
    d=directions@a;v=d*d+.020**2-dist**2
    return np.where((v>=0)&(d>0),d-np.sqrt(np.maximum(v,0)),1e4)
def render(prefix):
    mesh=[];labels=[];colors=[]
    def add(v,idx,name,rgb):
        v=(v-p-O)@C
        tr=v[np.array(idx)];mesh.append(tr)
        labels.extend([name]*len(tr));colors.extend([rgb]*len(tr))
    def solid(v,m,name,col):
        add(v@m[:3,:3].T+m[:3,3],ConvexHull(v).simplices,name,col)
    def box(size,m,name,col):solid(np.array(list(itertools.product([-.5,.5],repeat=3)))*size,m,name,col)
    for a in M['world']:
        tag=a['name']
        col=[115,136,155] if 'guard' in tag else [173,181,189]
        if 'size' in a:box(a['size'],frame(a),'stand',col)
        else:solid(np.array(a['vertices']),frame(a),'stand',col)
    layout=json.load(open('../../work/vr/layout.json'))
    for body,stem,col in layout['parts']:
        if not body.startswith(('left','right','robotiq')):continue
        if body.endswith('pad'):
            box([.027,.065,.0075],f[body],'jaw',[43,51,57]);continue
        raw=Path('../../work/vr',stem+'.msh').read_bytes()
        nv,nn,_,nf=np.frombuffer(raw,'<i4',4)
        v=np.frombuffer(raw,'<f4',nv*3,offset=16).reshape(-1,3)
        ff=np.frombuffer(raw,'<i4',nf*3,offset=16+12*(nn+nv)).reshape(-1,3)
        add(v@f[body][:3,:3].T+f[body][:3,3],ff,'jaw',[61,72,86])
    bat=f['tool0']@T(*objframe(0))
    box([.029250667,.112,.023],bat@T(v=[0,.006,0]),'handle',[171,136,99])
    for l,h,col in [(-.006,-.003,[43,43,54]),(-.003,.003,[205,180,140]),(.003,.006,[202,40,51])]:
        v=np.array([[.076*np.cos(i),.135+.079*np.sin(i),z] for z in [l,h] for i in np.arange(96)*np.pi/48])
        solid(v,bat,'blade',col)
    mesh=np.ascontiguousarray(np.concatenate(mesh))
    depth=np.full((240,424),5.);idx=np.full((240,424),-1,np.int32)
    lib=ct.CDLL(str(root/'raster.dylib'))
    lib.raster.argtypes=[ct.c_int]+[ct.c_void_p]*4;lib.raster.restype=None
    lib.raster(len(mesh),*[a.ctypes.data for a in (mesh,rays,depth,idx)])
    norm=np.cross(mesh[:,1]-mesh[:,0],mesh[:,2]-mesh[:,0])
    norm/=np.maximum(1e-14,np.linalg.norm(norm,axis=1,keepdims=True))
    norm*=-np.sign((norm*mesh[:,0]).sum(1,keepdims=True))
    L=np.array([-.32,-.86,-.4]);shade=.66+.45*np.maximum(0,norm@L)+.15*abs(norm[:,2])
    frameRGB=np.clip((np.array(colors)*shade[:,None])[idx],0,255).astype(np.uint8)
    frameRGB[idx<0]=[183,195,206]
    labs=np.array(labels)[idx];labs[idx<0]='sky'
    print('labels',np.unique(labs,return_counts=True))
    depth/=u[:,:,2]
    cv.imwrite(prefix+'.png',frameRGB[:,:,::-1])
    np.savez_compressed(prefix+'.npz',depth=depth,O=O,C=C,rays=directions,pixel=pixel,parts=labs)
def ball(rgb,z,b):
    dist=sphere(b);mask=dist<z
    norm=(directions[mask]*dist[mask,None]+O-b)/.020
    shade=.69+.43*np.maximum(0,norm@[.48,.45,.74])
    shade+=.10*np.maximum(0,-np.sum(norm*directions[mask],axis=1))
    spec=np.maximum(0,norm@[.44,.76,.475])**32
    out=rgb.copy()
    out[mask]=np.clip(shade[:,None]*[255,141,19]+spec[:,None]*60,0,255)
    v,w=np.where(dist<1e3)
    return out,[len(w),mask.sum(),w.min(),w.max(),v.min(),v.max()]
if __name__=='__main__':
    for i,name in enumerate(['stock','aim']):
        set_optics(i)
        render(name)
        depth=np.load(name+'.npz')['depth']
        rgb=cv.imread(name+'.png')[:,:,::-1]
        for h in [0,.043,.086,.14]:
            out,stat=ball(rgb,depth,np.array([0,0,.02+h]))
            print(name,h,stat)
            cv.imwrite(name+'-%d.png'%round(h*1000),out[:,:,::-1])
        print('O',O,'C',C,'ray to face',(-O)@C)
