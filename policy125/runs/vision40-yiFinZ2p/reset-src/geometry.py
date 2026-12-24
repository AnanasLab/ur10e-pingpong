"""Hold all other variables fixed and change only the profile of the rubber."""
from generate import *
import models
import time
import json
# width, tip-to-heel height, half-width at straight cut, neck of heel relative to reference
# Dimensions are plausible scenarios and not surveyed measurements.
PROFILES=[
 (149.,142.,38.,-2.),(155.,148.,44.,2.),(149.,148.,43.,2.),(155.,142.,39.,-2.),
 (152.,145.,41.,0.),(154.,145.,41.,0.),(152.,147.,41.,0.),(152.,145.,46.,2.5)]
def curve(which):
    width,length,heel,bend=PROFILES[which]
    original=models.blade_xy
    def shape(n=40):
        pts=original(n)*1e3
        x,y=pts.T
        a=np.maximum(0,(-y-36)/30)
        x+=np.sign(x)*(heel-41)*a*a
        y+=bend*np.minimum(1,(np.maximum(0,-y-15)/45))*(1-a*a)
        x*=width/152
        y*=length/145
        return pts*.001
    models.blade_xy=shape
def main(which):
    curve(which)
    z=dict(np.load('traj.npz'))
    seek=list(range(0,1700)) if which<4 else list(range(2744,3200))
    if which<4:seek=[i for i in seek if i%4==which]
    with setup() as task, open(f'variant-{which}.jsonl','w') as d:
        for k,i in enumerate(seek):
            part='shape_fit' if i<1550 else 'shape_val' if i<1700 else f'geometry{which}'
            g=z['grip'][i];side=int(z['side'][i])
            I,M,C,p,B=replay(task,z['state'][i,0],g,side,np.eye(3),True)
            rng=np.random.default_rng([37589,i])
            key=f'g{which}_{i:04}'
            for kind in ['images','masks']:Path('data',kind,part).mkdir(parents=True,exist_ok=True)
            a=[]
            for v,name in enumerate(NAMES):
                x,y,s=WINS[v]
                mask=M[name][y:y+s,x:x+s]
                m=2*(mask==92+side).astype('uint8')
                src=I[name][y:y+s,x:x+s]
                pr=profile(rng,False)
                im,m,q=augment(src,m,rng,pr,False)
                assert cv.imwrite(f'data/images/{part}/{key}_{v}.jpg',im[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,q])
                assert cv.imwrite(f'data/masks/{part}/{key}_{v}.png',m)
                a.append([x,y,s,0,int((m==2).sum()),float(pr[6]),float(pr[7])])
            d.write(json.dumps(dict(id=i,frame=0,key=key,split=part,empty=True,side=side,views=a,grip=g.tolist(),geometry=which))+'\n')
            if k%100==0:print(which,k,time.time(),flush=True)
    print('complete',which,len(seek))
if __name__=='__main__':main(int(sys.argv[1]))
