"""Matched free-flight trials for the Sorbonne rig. Lengths in m, times in s."""
import numpy as np,json
from functools import lru_cache
from pathlib import Path
import cv2 as cv
cv.setNumThreads(1)
SER=['218622271876','333422301701','341522301364']
MODES={'fast':[(424,240),(848,480)],'detail':[(640,480),(1280,800)],'square':[(424,240),(640,480)],'mixed':[(424,240),(1280,800)]}
CASES=[('drop',h) for h in (.12,.24,.34,.45)]+[('arc',h) for h in (.30,.45,.60)]
DT=1/180
G=9.81
def flight(i,kind,h):
    r=np.random.default_rng([190341,i])
    # Same draw across heights. Spatial jitter on both the tool and ball.
    arm=r.uniform(-.035,.035,2)
    xy=r.uniform(-.023,.023,2)
    vel=r.uniform(-.085,.085,2)
    e=r.uniform(.75,.90)
    dz=r.uniform(-.012,.012)
    k=r.uniform(.08,.16)
    hh=h+dz
    # Calibrate nominal outgoing velocity for a reference e=.825, drag=.12.
    speed=np.sqrt(G*np.expm1(2*.12*hh)/.12)
    impact=(e+(1+e)*(1-.825)/(1+.825))*speed
    x=np.r_[arm+xy,.020+(hh if kind=='drop' else .0005)]
    v=np.r_[vel,r.uniform(-.045,.045) if kind=='drop' else impact]
    data=[np.r_[0.,x,v]]
    for n in range(1,1101):
        a=np.array([0.,0.,-G])-k*np.linalg.norm(v)*v
        x=x+.001*v+.0000005*a;v=v+.001*a
        data.append(np.r_[n*.001,x,v])
        if x[2]<.02:break
    a=np.asarray(data)
    f=(a[-2,3]-.020)/(a[-2,3]-a[-1,3])
    a[-1]=a[-2]+f*(a[-1]-a[-2])
    return a,arm,e,k
@lru_cache(None)
def lens(j,size):
    for r in map(json.loads,Path('modes.jsonl').read_text().splitlines()):
        if r['sn']==SER[j] and r.get('size')==list(size):
            fx,fy,x,y=r['K'];d=np.array(r['D'])
            if j:
                x,y=size[0]-1-x,size[1]-1-y
                d[2:4]*=-1
            return np.array([[fx,0,x],[0,fy,y],[0,0,1.]]),d
    raise ValueError((j,size))
@lru_cache(None)
def mapping(j,size):
    from sorbonne.model import RIG
    r=RIG[['wrist','left','right'][j]];orig=np.array(r['K'])
    K,d=lens(j,size)
    w,h=size
    # D455 frames in the shared rig have both axes reversed. D and K already account for this.
    A=orig@np.linalg.inv(K)
    return A[:2],tuple(r['size'])
def resize(im,j,size):
    A,src=mapping(j,size)
    assert src==im.shape[1::-1]
    if A[0,0]>1.3:im=cv.GaussianBlur(im,(5,5),.36*A[0,0])
    return cv.warpAffine(im,A,size,flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)
def detect(img,ref,j,size):
    # Empty-view reference from the same STATIC pose, no labels or simulated ball states.
    # Limit the region only by a fixed camera-specific crop.
    w,h=size;K,d=lens(j,size)
    low,high=[(.21,.79),(.08,.55),(.48,.94)][j]
    x,y=int(w*low),int(w*high)
    f=img[:,x:y];g=ref[:,x:y]
    delta=cv.absdiff(f,g)
    diff=cv.max(cv.max(delta[:,:,0],delta[:,:,1]),delta[:,:,2])
    mask=cv.inRange(diff,32,255) & cv.inRange(cv.cvtColor(f,cv.COLOR_RGB2GRAY),98,255)
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    outlines,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    found=[]
    for loop in outlines:
        a,b,c,e=cv.boundingRect(loop)
        area=cv.contourArea(loop)
        if min(a,b)<1 or b+e>=h-1 or a+c>=y-x-1 or not .38<c/e<1.8:continue
        scale=K[0,0]*(.12 if not j else .049)
        if not (.42*scale<c<1.75*scale and .10*scale**2<area<3.0*scale**2 and area/(c*e)>.41):continue
        M=cv.moments(loop)
        found.append((area,M['m10']/area+x,M['m01']/area,c,e))
    if not found:return [np.nan]*4
    _,u,v,c,e=max(found)
    return [u,v,c,e]
