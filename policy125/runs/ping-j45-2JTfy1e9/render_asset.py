"""Sorbonne Lab renderer, scene.capture only. Decode actual poses of the two free bodies."""
from rig import configure,ctrl,NAMES
from task import Task
from sensor import render_on
import numpy as np, cv2 as cv, models, subprocess,sys
from scipy.spatial.transform import Rotation
from pathlib import Path
cv.setNumThreads(1)
orig=models.solids
def bare():
    for nm,m,col,rough in orig():
        if nm in ('red','black','red-sponge','black-sponge'):continue
        if nm.startswith('ply'):
            v=m.vertices
            v[:,0]*=.150/.152
            v[:,1]=(v[:,1]+.208)*(.157/.145)-.207
            v[:,2]*=.0062/.0063
            # Apply the same shoulder correction as used for the collision mesh.
            import xml.etree.ElementTree as ET
            xy=np.fromstring(ET.parse('paper.xml').find(".//mesh[@name='oval']").get('vertex'),sep=' ').reshape(-1,3)
            ref=models.blade_xy(9); y=(.079-ref[:,1])*(.157/.145)-.207
            c=(xy[0,0]/(ref[0,0]*.15/.152)-1)/(y[0]-y[ref[:,0].argmax()])**2
            v[:,0]*=1+c*(v[:,1]-y[ref[:,0].argmax()])**2
        if nm.startswith(('handle','badge')):
            v=m.vertices;y=v[:,1]
            v[:,1]=np.where(abs(y)>.031,np.sign(y)*(.031+(abs(y)-.031)*.019/.025),y)
        yield nm,m,col,rough
models.solids=bare
configure()
