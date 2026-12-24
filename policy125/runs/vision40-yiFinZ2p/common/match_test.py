from stereo import *
from rig import configure
cams=configure()
for j,v in enumerate([[0.,0.,.026],[.006,-.008,.117],[0.,0.,.325],[-.05,-.10,.082],[.05,.07,.086]]):
    for side in ('left','right'):
        img=cv.imread(f'samples/rim-{j}-{side}.png')[:,:,::-1].copy()
        eye=cams['wrist'][:3,3]
        ray=(P+v-eye)/np.linalg.norm(P+v-eye)
        for err in [.007,-.004]:
            result=refine(img,side,cams[side],eye,v+err*ray,(120 if side=='left' else 635,0))
            print(j,side,err,None if result is None else ((result[0]-v)*1e3).round(2),None if result is None else round(result[1]))
