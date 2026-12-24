"""Kawazoe & Suzuki 2003, Table 1, BISIDE without rubber.
Body y toward butt, x across, z out of plane. SI units.
"""
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import brentq
import json
from pathlib import Path
M=.0915
L=.100
C=.130-L/2
THICK=.0062
def fmt(x):return ' '.join(f'{v:.13g}' for v in x)
def install(root,mode,damping):
    b=root.find(".//body[@name='racket']")
    for geom in b.findall('geom'):
        geom.attrib.pop('mass',None)
        geom.set('density','0')
        geom.set('rgba','0.78 0.53 0.26 1' if geom.get('name')=='rubber' else '0.47 0.31 0.19 1')
    for mesh in root.findall('.//mesh'):
        nm=mesh.get('name')
        if nm not in ('butt','neck','oval'):continue
        v=np.fromstring(mesh.get('vertex'),sep=' ').reshape(-1,3)
        if nm!='oval':
            v[:,1]=np.sign(v[:,1])*(.031+(abs(v[:,1])-.031)*(.050-.031)/(.056-.031))
        else:
            v[:,2]*=THICK/.012
            v[:,0]*=.150/.152
            v[:,1]=(v[:,1]+.079)*(.157/.145)-.078
            # Keep projected width, length and shoulders. Tune fullness to 185 cm².
            def xy(a):
                q=v[:,:2].copy()
                q[:,0]*=1+a*((q[:,1]-v[np.argmax(abs(v[:,0])),1])/.0785)**2
                return q
            a=brentq(lambda a:ConvexHull(xy(a)).volume-.0185,-.6,.5)
            v[:,:2]=xy(a)
            xy0=v[ConvexHull(v[:,:2]).vertices,:2].copy()
            xy0[:,1]-=.129
        mesh.set('vertex',fmt(v.ravel()))
    # Exact area moments for the simulated outline as a uniform plate.
    u=xy0; v=np.roll(u,-1,axis=0)
    w=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    A=w.sum()/2
    G=((u+v)*w[:,None]).sum(0)/(6*A)
    S=((u*u+v*v+u*v)*w[:,None]).sum(0)/(12*A)-G*G
    head=-G[1]
    mb=M*C/head
    mh=M-mb
    z2=(mb*THICK**2+mh*.023**2)/12
    ix=mb*(S[1]+(head-C)**2)+mh*(L**2/12+C**2)+z2
    iy=mb*S[0]+mh*.02925**2/12+z2
    if mode=='paper':
        ix,iy=.00110,.000155
    elif mode!='geometry':raise ValueError(mode)
    I=[ix,iy,ix+iy-2*z2]
    ET.SubElement(b,'inertial',mass=str(M),pos=fmt([0,-C,0]),diaginertia=fmt(I))
    root.findall('.//pair')[-1].set('solref',fmt([-237500,-damping]))
    return dict(model=mode,mass_kg=M,com_from_butt_m=C+L/2,com_y_m=-C,area_cm2=A*1e4,
                size_m=np.ptp(xy0,axis=0).tolist()+[THICK],inertia_kg_m2=I,handle_mass_est_kg=mh,damping=damping)
