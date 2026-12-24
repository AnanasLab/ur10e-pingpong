"""Sorbonne Lab renderer, scene.capture only. Decode actual poses of the two free bodies."""
from rig import configure,ctrl,NAMES
from task import Task
from sensor import render_on
import numpy as np, cv2 as cv, models, subprocess,sys
from scipy.spatial.transform import Rotation
from pathlib import Path
src=sys.argv[1]
ep=int(sys.argv[2])
x=np.load(src+'-trace.npz')[str(72+ep)]
frames=min(600,int(x[-1,38]*60))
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
from contextlib import ExitStack
with ExitStack() as stack:
    task=stack.enter_context(Task(False,width=.0285))
    scene=task.e.scene
    render_on(task,NAMES)
    task.reset()
    cams={}
    for i in range(frames):
        stamp=.008+i/60
        f=(stamp-.008)/.008;j=int(f);a=f-j
        row=x[j]*(1-a)+x[min(j+1,len(x)-1)]*a
        L=ctrl.poses(ctrl.target(row[:6],.0285))
        O=scene.truth['objects']
        for k,r in [('ball',6),('racket',13)]:
            obj=O[k];T=obj['pose']
            T[:3,3]=row[r:r+3]
            q=x[j,r+3:r+7].copy();u=x[min(j+1,len(x)-1),r+3:r+7]
            q=q*(1-a)+a*u*np.sign(q@u)
            T[:3,:3]=Rotation.from_quat(np.roll(q,-1)).as_matrix()
        rgb=scene.capture(L,O)
        for k in NAMES:
            im=rgb[k]
            if i==0:
                h,w=im.shape[:2];print(k,w,h)
                cams[k]=stack.enter_context(subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','60','-i','pipe:0','-an','-vcodec','libx264','-preset','veryfast','-threads','3','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',src+'-'+k+'.mp4'],stdin=subprocess.PIPE))
            if i in (0,15,17,18,24,46,57,79,174):
                cv.imwrite(f'{src}-{k}-{i}.jpg',im[:,:,::-1])
            cams[k].stdin.write(im.tobytes())
        if i%100==0:print('rendered',i)
print('complete',frames)
