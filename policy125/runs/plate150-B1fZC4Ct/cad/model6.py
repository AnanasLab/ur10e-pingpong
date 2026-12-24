"""Two-piece 150 mm paddle. mm. Requires cadquery-ocp-novtk==8.0.1.1.0, numpy and trimesh.
Run with Python 3.11 in a fresh directory. +Z points away from the back of the sheet.
"""
from pathlib import Path
import math, numpy as np, trimesh as tm
from OCP.gp import gp_Ax2,gp_Pnt as P,gp_Vec as V,gp_Dir as D,gp_Trsf
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace,BRepBuilderAPI_MakePolygon,BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox,BRepPrimAPI_MakePrism,BRepPrimAPI_MakeCylinder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse,BRepAlgoAPI_Cut,BRepAlgoAPI_Common
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.StlAPI import StlAPI_Writer
from OCP.TopoDS import TopoDS
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_SOLID,TopAbs_EDGE
from OCP.XCAFDoc import XCAFDoc_DocumentTool as DT,XCAFDoc_ColorGen
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString as S
from OCP.TDataStd import TDataStd_Name
from OCP.Quantity import Quantity_Color,Quantity_TOC_sRGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs,STEPControl_Reader

out=Path('outputs'); tmp=Path('work')
out.mkdir(exist_ok=True); tmp.mkdir(exist_ok=True)
# Nominal sheet, clearances per edge and through thickness.
L=150.; T=2.; XY=.35; DZ=.14
a=L/2+XY; b=a+3.2; slot=T+DZ; deck=2.8
wall=4.8; cover=3.8; lip=2.8; joint=.6
# mm. Dimensions for a nominal 150 x 150 x 2 sheet.
stop=.50; crown=.28; endgap=.48
sx=L/2; edge=sx+wall; nose=sx-cover
grip=40.; height=40.; end=-4.; top=deck+height
axis=deck+4.8
pitch=20.
ribs=[pitch*(i-3.5) for i in range(8)]
stations=[pitch*i for i in (-3,-1,1,3)]
rail_top=7.6
crest_half=1.4
run_per_rise=1.16
seat=6.5; hole=2.5; nut_af=4.35; head_d=4.6
def box(x,y,z,X,Y,Z):
    return BRepPrimAPI_MakeBox(P(x,y,z),X-x,Y-y,Z-z).Shape()
def poly(pts,v):
    wire=BRepBuilderAPI_MakePolygon()
    for p in pts: wire.Add(P(*p))
    wire.Close()
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(),V(*v)).Shape()
def cyl(x,X,y,z,r):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(P(x,y,z),D(1,0,0)),r,X-x).Shape()
def hexagon(x,X,y,z,af):
    r=af/math.sqrt(3)
    return poly([(x,y+r*math.cos(i*math.pi/3),z+r*math.sin(i*math.pi/3)) for i in range(6)],(X-x,0,0))
def bounds(s):
    bb=Bnd_Box();BRepBndLib.AddOptimal_s(s,bb,False,False)
    return np.round([*bb.CornerMin().Coord(),*bb.CornerMax().Coord()],5)
def sub(s,kind=TopAbs_SOLID):
    it=TopExp_Explorer(s,kind)
    while it.More():
        yield it.Current();it.Next()
def clean(s):
    op=ShapeUpgrade_UnifySameDomain(s,True,True,False);op.Build()
    return op.Shape()
def solid(s):
    s=clean(s);q=list(sub(s))
    assert len(q)==1 and BRepCheck_Analyzer(s).IsValid()
    return q[0]
def boolean(s,t,op):
    p=op(s,t);assert p.IsDone()
    return p.Shape()
def join(s,*others):
    for t in others: s=boolean(s,t,BRepAlgoAPI_Fuse)
    return clean(s)
def cut(s,t):return boolean(s,t,BRepAlgoAPI_Cut)
def vol(s):
    g=GProp_GProps();BRepGProp.VolumeProperties_s(s,g)
    return g.Mass()
def fillet(s,r,fn):
    op=BRepFilletAPI_MakeFillet(s)
    for e in sub(s,TopAbs_EDGE):
        if fn(*bounds(e)):op.Add(r,TopoDS.Edge(e))
    op.Build();assert op.IsDone()
    return op.Shape()
def reflect(s):
    tr=gp_Trsf();tr.SetMirror(gp_Ax2(P(),D(1,0,0)))
    return BRepBuilderAPI_Transform(s,tr,True).Shape()
def translate(p,x=0.,y=0.,z=0.):
    tr=gp_Trsf();tr.SetTranslation(V(x,y,z));return BRepBuilderAPI_Transform(p,tr,True).Shape()
def cap():
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge as E,BRepBuilderAPI_MakeWire as W
    # Very shallow cylindrical seat in the support, extruded parallel to seam
    w=W()
    p0=P(0,-b,-crown);p1=P(sx,-b,0);p2=P(sx,-b,.35);p3=P(0,-b,.35)
    w.Add(E(GC_MakeArcOfCircle(p0,P(sx/2,-b,-crown*.75),p1).Value()).Edge())
    for l,r in [(p1,p2),(p2,p3),(p3,p0)]:w.Add(E(l,r).Edge())
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w.Wire()).Face(),V(0,2*b,0)).Shape()
def port(x,X,y,z,r):
    # Axis along X, build direction +Y. Tangents at 45 degrees above the bore.
    k=r/math.sqrt(2)
    return join(cyl(x,X,y,z,r),poly([(x,y+k,z-k),(x,y+2*k,z),(x,y+k,z+k)],(X-x,0,0)))
def base():
    # Start at -b, drive the entire bearing profile through +Y.
    p=box(0,-b,0,edge,b,deck)
    if crown:p=join(p,cap())
    strip=box(73.4,-b,deck-.5,edge,b,7.6)
    strip=fillet(strip,1.65,lambda x,y,z,X,Y,Z:x==X==edge and Y-y>150 and z==Z==7.6)
    channel=box(nose,-b,-slot-lip,edge,b,deck-.1)
    channel=fillet(channel,1.10,lambda x,y,z,X,Y,Z:x==X and Y-y>150 and z==Z==round(-slot-lip,5))
    # At each end a 3.8 mm wide stop closes just the slot.
    channel=cut(channel,box(60,-a,-slot,sx,a,.4))
    channel=fillet(channel,.48,lambda x,y,z,X,Y,Z:x==X==nose and Y-y>145 and z==Z==round(-slot,5))
    # Clear the gap beneath the sheet on the full length.
    channel=cut(channel,box(60,-a,0,sx,a,10))
    p=join(p,channel,strip)
    g=box(0,-b,deck-.5,grip/2,end,top)
    g=fillet(g,2.,lambda x,y,z,X,Y,Z:x==X==grip/2 and Y-y>60 and z==Z==top)
    spine=box(0,end-1,deck-.5,10.4,b,14)
    spine=fillet(spine,1.8,lambda x,y,z,X,Y,Z:x==X==10.4 and Y-y>60 and z==Z==14)
    p=join(p,g,spine)
    # Identical mirrored ramps. The whole crown lies in the plane of the rail.
    toe=crest_half+run_per_rise*(rail_top-deck+.35)
    for y in ribs:
        pts=[(y-toe,deck-.35),(y+toe,deck-.35),(y+crest_half,rail_top),(y-crest_half,rail_top)]
        rib=poly([(9.4,Y,Z) for Y,Z in pts],(66.,0,0))
        rib=fillet(rib,1.35,lambda x,y0,z,X,Y,Z:X-x>50 and z==Z==rail_top)
        p=join(p,rib)
    p=fillet(p,1.15,lambda x,y,z,X,Y,Z:X-x>46 and y==Y and z==Z==deck)
    p=cut(p,box(-1,-95,-10,joint/2,95,60))
    if stop:
        for yc in stations[:2]:
            v=(joint-stop)/2
            land=poly([(v,yc-11,37.),(1.,yc-12.25,37.),(1.,yc+12.25,37.),(v,yc+11,37.)],(0,0,5.4))
            p=join(p,land)
    for y in stations:p=cut(p,port(-1,30,y,axis,hole/2))
    return solid(p)
def make_half(s,left):
    for y in stations:
        s=cut(s, port(seat,30,y,axis,head_d/2) if left else hexagon(seat,30,y,axis,nut_af))
        if y<0:s=cut(s,port(10,30,y,axis,2.9))
    return solid(reflect(s) if left else s)
def fasteners(y):
    z=axis
    screw=join(cyl(-seat-2,-seat,y,z,1.9),cyl(-seat,16-seat,y,z,1.))
    screw=fillet(screw,.16,lambda x,y,z,X,Y,Z:x==X==-seat-2)
    screw=solid(cut(screw,hexagon(-seat-2.5,-seat-.85,y,z,1.5)))
    nut=solid(cut(hexagon(seat,seat+1.6,y,z,4),cyl(4,10,y,z,1.02)))
    return screw,nut
def step(path,items):
    doc=TDocStd_Document(S('BinXCAF'))
    st=DT.ShapeTool_s(doc.Main());ct=DT.ColorTool_s(doc.Main())
    for name,s,color in items:
        label=st.AddShape(s,False);TDataStd_Name.Set_s(label,S(name))
        ct.SetColor(label,Quantity_Color(*(v/255 for v in bytes.fromhex(color)),Quantity_TOC_sRGB),XCAFDoc_ColorGen)
    writer=STEPCAFControl_Writer();writer.Transfer(doc,STEPControl_AsIs);writer.Write(str(path))
    rd=STEPControl_Reader();rd.ReadFile(str(path));rd.TransferRoots();q=list(sub(rd.OneShape()))
    assert len(q)==len(items)
    for p,(_,original,_) in zip(q,items):
        print("recheck",BRepCheck_Analyzer(p).IsValid(),vol(p)-vol(original),bounds(p),bounds(original))
        assert BRepCheck_Analyzer(p).IsValid() and abs(vol(p)-vol(original))<max(.01,vol(original)*1.e-5) and np.allclose(bounds(p),bounds(original))
    return q
def mesh(p,path,tol=.03):
    BRepMesh_IncrementalMesh(p,tol,False,.08,False)
    w=StlAPI_Writer();w.ASCIIMode=False;w.Write(p,str(path))
    return tm.load_mesh(path)
def generate():
    p=base();left=make_half(p,True);right=make_half(p,False)
    # Unloaded shapes set before insertion. Opposing parts and fasteners spaced in X.
    items=[('A_head',translate(left,x=-11),'214757'),('B_nut',translate(right,x=11),'214757'),('Al_150x150x2',box(-75,-75,-T-crown,75,75,-crown),'CBD2DB')]
    for i,y in enumerate(stations):
        screw,nut=fasteners(y)
        items.extend([('M2x16_'+str(i+1),translate(screw,x=-40),'E89A37'),('Nut_M2_'+str(i+1),translate(nut,x=40),'E89A37')])
    parts=step(out/'Paddle-150-v6.step',items)
    for i,(name,_,color) in enumerate(items):
        s=parts[i]
        for t in parts[:i]:
            if np.all(np.minimum(bounds(s)[3:],bounds(t)[3:])-np.maximum(bounds(s)[:3],bounds(t)[:3])>1e-6):
                intersect=boolean(s,t,BRepAlgoAPI_Common); print("interference check",i,vol(intersect),flush=True); assert abs(vol(intersect))<.0001
        if i>1:continue
        sign=1 if i else -1
        s=translate(s,x=-11*sign)
        m=mesh(s,tmp/(name+'.stl'),.0025)
        print(name,bounds(s),round(vol(s),2),m.is_volume,len(m.faces),m.volume,flush=True)
        assert m.is_volume and abs(m.volume-vol(s))<10.
        # The MODELLED stops are solid between y=-75 and +75.
        # Check the central 4 mm of wall thickness and the entire lip root.
        for test in (box(75,-75,-2,79,75,0),box(72.4,-75,-slot-lip+.02,76,75,-slot-.02)):
            if not i:test=reflect(test)
            inter=vol(boolean(s,test,BRepAlgoAPI_Common))
            print('continuous',inter,vol(test))
            assert abs(inter-vol(test))<1.e-4
        # Long axis vertical, handle end on plate. Ramp ribs grow from the continuous deck.
        m.apply_transform(np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,b],[0,0,0,1]]))
        m.apply_translation([-m.bounds[:,0].mean(),-m.bounds[:,1].mean(),-m.bounds[0,2]])
        path=out/(name+'-v6.stl');m.export(path)
        check=tm.load_mesh(path)
        assert check.is_volume and np.allclose(check.extents,[edge-(joint-stop)/2,top+slot+lip,2*b]) and abs(check.volume-vol(s))<10
    print('STEP and STL checks passed')
if __name__=='__main__':generate()
