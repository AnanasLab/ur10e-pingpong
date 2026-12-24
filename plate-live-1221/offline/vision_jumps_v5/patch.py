from pathlib import Path
src=Path('original.py').read_text()
a=src.index('class SideDetections:')
src=src[:a]+'''# Bound apparent diameter using the calibrated side ray through the nominal
# X plane. Use the short dimension to tolerate motion blur.
def oversized(j,box):
    from fusion import OFF
    c=CAMS[j]
    o,u=ray(j,box[:2]-.5+OFF[j])
    depth=(FACE[0]+SHIFT[0]-o[0])*(u@np.asarray(c['T'])[:3,2])/u[0]
    diameter=.040*max(c['K'][0][0],c['K'][1][1])
    return depth>0 and min(box[2],box[3])*depth>1.65*diameter

'''+src[a:]
src=src.replace('self.wall=self.corner=', 'self.size=0;self.wall=self.corner=').replace('if j==1 and (x-262)','if oversized(j,box):\n                self.size+=1\n            elif j==1 and (x-262)').replace('wall_rejections=run.side.wall','size_rejections=run.side.size,wall_rejections=run.side.wall')
Path('candidate.py').write_text(src)
