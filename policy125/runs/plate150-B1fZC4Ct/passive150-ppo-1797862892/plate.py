"""Paddle-150-v6, SI. The reference is the centre of the playing surface."""
import numpy as np,trimesh as tm,json
from pathlib import Path
from xml.etree import ElementTree as ET
from scipy.spatial.transform import Rotation
from functools import lru_cache
FACE=np.array([.100,-1.030,.15708])
WIDTH=.03960
GRIP=np.array([0.,.04139474,-.02508])
def setpose():
    from stock import Q,P
    Q[:]=np.load('qwin.npy');P[:]=FACE
@lru_cache(None)
def parts():
    out=[]
    for part,grams in [('A_head',101.67),('B_nut',101.65)]:
        mesh=tm.load_mesh('cad/work/'+part+'.stl')
        mesh.vertices=mesh.vertices*np.array([1,-1,-1])*.001-[0,0,.00228]
        assert mesh.is_volume
        out.append((part,mesh,grams/1000,(.044,.13,.16),.68))
    al=tm.creation.box([.15,.15,.002]);al.apply_translation([0,0,-.001])
    out.append(('aluminium',al,.1215,(.63,.67,.70),.26))
    for j,y in enumerate([-.06,-.02,.02,.06]):
        for n,r,l,x,s in [('bolt',.001,.016,.0015,24),('head',.0019,.002,-.0075,24),('nut',.00231,.0016,.0073,6)]:
            obj=tm.creation.cylinder(r,l,sections=s)
            obj.apply_transform(tm.transformations.rotation_matrix(np.pi/2,[0,1,0]))
            obj.apply_translation([x,y,-.00988])
            out.append((n+str(j),obj,7850*(obj.volume-(.001**2*np.pi*l if n=='nut' else 0)),(.4,.4,.4),.42))
    return out
def props():
    M=sum(x[2] for x in parts())
    com=sum(m.center_mass*w for _,m,w,*a in parts())/M
    I=np.zeros((3,3))
    for _,m,w,*a in parts():
        r=m.center_mass-com
        I+=w*(m.moment_inertia/m.volume+np.eye(3)*r.dot(r)-np.outer(r,r))
    return M,com,I
def vec(v):return ' '.join(map(str,np.ravel(v)))
def install(root):
    B=root.find(".//body[@name='racket']")
    B.set('pos',vec(FACE))
    for el in list(B):
        if el.tag!='freejoint':B.remove(el)
    mass,com,I=props()
    ET.SubElement(B,'inertial',mass=str(mass),pos=vec(com),fullinertia=vec(I[[0,1,2,0,0,1],[0,1,2,1,2,2]]))
    def box(name,sz,pos):
        ET.SubElement(B,'geom',name=name,type='box',size=vec(np.array(sz)/2),pos=vec(pos),density='0',friction='.57 .0004 .0001',condim='4',solref='.00408 2',solimp='.99 .999 .0005')
    box('obj_racket_0',[.040,.07455,.040],[0,.041275,-.02508])
    box('rubber',[.15,.15,.002],[0,0,-.001])
    box('deck',[.1596,.1571,.00308],[0,0,-.00354])
    box('keel',[.0208,.08255,.0112],[0,-.037275,-.01068])
    for sign in [-1,1]:
        box('lip'+str(sign),[.0086,.1571,.0028],[sign*.0755,0,.00126])
        box('rail'+str(sign),[.0048,.1571,.00988],[sign*.0774,0,-.00494])
        for k,y in enumerate(np.arange(-70,71,20)):
            box('rib%d_%d'%(sign,k),[.064,.006,.0048],[sign*.042,y*.001,-.00748])
    Path('mass.json').write_text(json.dumps(dict(mass_kg=mass,com_m=com.tolist(),inertia_kgm2=I.tolist()),indent=2))
    print('plate',mass,com)
