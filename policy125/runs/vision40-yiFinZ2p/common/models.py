"""Original table-tennis props, SI coordinates. Blade normal +Z, handle centre at origin."""
import numpy as np
from scipy.interpolate import PchipInterpolator
def blade_xy(n=40):
    # Eased convex shoulders, narrower heel above the handle.
    segments=[((41,-66),(47,-65),(54,-60),(58,-54)),
              ((58,-54),(71,-39),(76,-24),(76,3)),
              ((76,3),(76,46),(47,79),(0,79))]
    p=[]
    for a,b,c,d in segments:
        t=np.linspace(0,1,n,endpoint=False)[:,None]
        p.extend((1-t)**3*a+3*t*(1-t)**2*b+3*t*t*(1-t)*c+t**3*d)
    return np.vstack([p,[0,79],np.array(p)[::-1]*[-1,1]])*.001
def handle_ring(s,znum=40):
    t=np.arange(znum)*2*np.pi/znum
    width=PchipInterpolator([-56,-54,-49,-33,-8,16,35,47,55,56],[15.6,16.95,16.7,15.2,14.625,14.625,14.9,15.3,15,14])(s)
    h=PchipInterpolator([-56,-54,-46,26,42,52,56],[10,11.55,11.7,11.5,11,8,4.5])(s)
    def f(v):return np.sign(v)*abs(v)**.56
    return np.c_[width*f(np.cos(t)),np.full_like(t,-s),h*f(np.sin(t))]*.001
def solids():
    import trimesh as tm
    def mesh(v,f):
        m=tm.Trimesh(v,f,process=False);m.fix_normals();return m
    def slab(z0,z1,scale=1):
        a=blade_xy(23)*scale
        a[:,1]=-a[:,1]-.129
        n=len(a);i=np.arange(n);j=(i+1)%n
        V=np.vstack([np.c_[a,np.full(n,z)] for z in (z0,z1)]+[[[0,-.129,z0],[0,-.129,z1]]])
        return mesh(V,np.vstack([np.c_[i,j,j+n],np.c_[i,j+n,i+n],np.c_[i,2*n+0*i,j],np.c_[i+n,j+n,2*n+1+0*i]]))
    # Seven wood plies and two independently coloured sheets of rubber on sponge.
    for i in range(7):
        yield 'ply'+str(i),slab((i-3.5)*.0009,(i-2.5)*.0009),[(.72,.44,.19),(.25,.095,.032),(.59,.32,.12),(.87,.65,.33),(.59,.32,.12),(.25,.095,.032),(.72,.44,.19)][i],.73
    for name,z0,z1,c in [('red-sponge',.00315,.005,(.91,.30,.038)),('red',.005,.006,(.71,.013,.019)),('black-sponge',-.005,-.00315,(.91,.30,.038)),('black',-.006,-.005,(.021,.022,.023))]:
        yield name,slab(z0,z1,.995 if 'sponge' not in name else .998),c,.79
    # Flared laminated grip, with longitudinal maple and dark inlays.
    samples=[-56,-55,-54,-52,-49,-45,-40,-35,-30,-25,-20,-15,-10,-5,0,10,15,20,25,30,35,39,42,45,48,50,52,54,55,56]
    n=128;V=np.vstack([handle_ring(s,n) for s in samples]);L=len(V)
    F=[[] for _ in range(5)]
    for k in range(len(samples)-1):
        for i in range(n):
            a=k*n+i;b=k*n+(i+1)%n
            x=abs(np.cos((i+.5)*2*np.pi/n))**.56;z=abs(np.sin((i+.5)*2*np.pi/n))**.56
            col=3 if z<.25 else 1 if .28<x<.365 or .68<x<.715 else 2 if x<.28 else 0
            F[col].extend([[a,b,b+n],[a,b+n,a+n]])
    for i in range(n):
        j=(i+1)%n
        F[-1].extend([[L,i,j],[L+1,L-n+j,L-n+i]])
    V=np.vstack([V,[0,.056,0],[0,-.056,0]])
    for k,c in enumerate([(.29,.24,.16),(.38,.31,.21),(.31,.27,.18),(.61,.39,.16),(.18,.13,.09)]):
        if not F[k]:continue
        m=tm.Trimesh(V,F[k],process=False);m.remove_unreferenced_vertices()
        yield 'handle'+str(k),m,c,.51
    for r,cc in enumerate([(.025,.019,.013),(.9,.51,.06),(.66,.035,.023)]):
        vv=[];ff=[]
        for sign in (-1,1):
            for face in (-1,1):
                i=len(vv)
                for u,h in [(0,0),(13,0),(13,3),(0,3)]:
                    vv.append([sign*u*.001,(-13+u*.56+h+4*r)*.001,face*(.0117-.0000012*u**2)])
                ff.extend([[i,i+1,i+2],[i,i+2,i+3]])
        yield 'handleV'+str(r),tm.Trimesh(vv,ff,process=False),cc,.65
    # Small brass and dark enamel badge on the top of the grip.
    for i,(r,c) in enumerate([(5.2,(.77,.49,.16)),(4.35,(.013,.035,.046))]):
        m=tm.creation.cylinder(r*.001,height=.00025,sections=48)
        m.apply_translation([0,-.032,.01142+i*.00016])
        yield 'badge'+str(i),m,c,.38
    # Nominal 40 mm matte white celluloid-style shell, analytic sphere for contacts.
    yield 'white',tm.creation.icosphere(subdivisions=5,radius=.020),(.91,.896,.84),.90
    # Thin graphite ink. A small original three-diamond 40+ mark conforms to the shell.
    V=[];F=[]
    def stroke(a,b,w):
        a,b=np.array(a),np.array(b)
        n=np.array([a[1]-b[1],b[0]-a[0]]);n=n/np.linalg.norm(n)*w*.5
        t=np.linspace(a,b,13)
        for u,v in zip(t[:-1],t[1:]):
            i=len(V)
            for x,z in [u-n,v-n,v+n,u+n]:
                V.append([x,np.sqrt(20.012**2-x*x-z*z),z])
            F.extend([[i,i+1,i+2],[i,i+2,i+3]])
    for x in [-2.3,0,2.3]:
        stroke([x-.46,1.86],[x+.46,1.86],.76)
    for line in [[[-3.5,.55],[-3.5,-1.25],[-1.6,-1.25]],[[-1.94,.55],[-1.94,-2.25]],[[2.65,.1],[2.65,-1.86]],[[1.65,-.88],[3.65,-.88]]]:
        for a,b in zip(line,line[1:]):stroke(a,b,.33)
    r=np.linspace(0,np.pi*2,26);o=np.c_[np.cos(r)*.94,np.sin(r)*1.3-.83]
    for a,b in zip(o,o[1:]):stroke(a,b,.33)
    yield 'ink',tm.Trimesh(np.array(V)*.001,F,process=False),(.50,.021,.042),.87
def export():
    import trimesh as tm
    from pathlib import Path
    root=Path('models');root.mkdir(exist_ok=True)
    a=tm.Scene();b=tm.Scene()
    for name,m,c,r in solids():
        rgba=[*np.rint(np.power(c,1/2.2)*255).astype(int).tolist(),255]
        m.visual=tm.visual.TextureVisuals(material=tm.visual.material.PBRMaterial(name=name,baseColorFactor=rgba,metallicFactor=0.,roughnessFactor=r,doubleSided=True))
        (b if name in ('white','ink') else a).add_geometry(m,geom_name=name,node_name=name)
    for name,sc in [('racket',a),('white-40',b)]:
        path=root/(name+'.glb');sc.export(path)
        obj=tm.load(path,force='scene')
        print(name,obj.bounds,obj.extents,len(obj.geometry))
if __name__=='__main__':export()
