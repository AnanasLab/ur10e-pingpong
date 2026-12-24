"""Second detector for low contrast against bright backgrounds, with a frozen background at the start of each flight."""
from experiment import *
def contrast(img,ref,j,size):
    w,h=size;K,d=lens(j,size)
    low,high=[(.21,.79),(.08,.55),(.48,.94)][j]
    x,y=int(w*low),int(w*high)
    f=img[:,x:y];g=ref[:,x:y]
    delta=cv.absdiff(f,g)
    diff=cv.max(cv.max(delta[:,:,0],delta[:,:,1]),delta[:,:,2])
    # Keep faint edges; trim the shadow by limiting size, depth of contour and eccentricity.
    mask=cv.inRange(diff,9,255) & cv.inRange(cv.cvtColor(f,cv.COLOR_RGB2GRAY),75,255)
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    found=[]
    for loop in contours:
        a,b,c,e=cv.boundingRect(loop)
        if min(a,b)<1 or b+e>=h-1 or a+c>=y-x-1 or not .32<c/e<1.75:continue
        scale=K[0,0]*(.12 if not j else .049)
        if not .60*scale<c<1.80*scale:continue
        area=cv.contourArea(loop)
        if not (.25*scale**2<area<3.6*scale**2 and area/(c*e)>.39):continue
        hull=cv.convexHull(loop);M=cv.moments(hull)
        found.append((area,M['m10']/M['m00']+x,M['m01']/M['m00'],c,e))
    if not found:return [np.nan]*4
    _,u,v,c,e=max(found)
    return [u,v,c,e]
