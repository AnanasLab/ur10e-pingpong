"""Identify the metal rectangle from three empty-paddle images in calibrated windows."""
import numpy as np, cv2 as cv
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from projection import project
FACE=np.array([.1,-1.03,.15708])
from pathlib import Path
import json
OFF=np.array([[92,0],[64,0],[266,0]])
CORNERS=np.array([[-.0712,-.075,0],[.0712,-.075,0],[.0712,.075,0],[-.0712,.075,0]])
def segment(im,j,center,basis,inner=False):
    tar=project(center+CORNERS@basis.T,j)-OFF[j]
    area=abs(cv.contourArea(tar.astype('float32')))
    gray=cv.cvtColor(im,cv.COLOR_RGB2GRAY)
    best=None
    for th in (range(65,256,5) if inner else range(90,245,10)):
        cs,_=cv.findContours((gray>=th).astype('uint8'),cv.RETR_LIST if inner else cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
        for c in cs:
            if not .48*area<cv.contourArea(c)<1.55*area:continue
            hull=cv.convexHull(c)
            pts=cv.approxPolyDP(hull,.027*cv.arcLength(hull,True),True)[:,0]
            if len(pts)!=4:continue
            opts=[np.roll(u,k,axis=0) for k in range(4) for u in (pts,pts[::-1])]
            score=np.linalg.norm(opts-tar,axis=(1,2))
            if min(score)>[105,44,40][j]:continue
            if best is None or min(score)<best[0]:best=min(score),opts[np.argmin(score)],c[:,0]
    if best is None:return
    _,corn,pts=best
    # Keep interior edge pixels near each line. Half a pixel accounts for a binary contour's inset.
    lines=[]
    for p,q in zip(corn,np.roll(corn,-1,axis=0)):
        v=(q-p)/np.linalg.norm(q-p);n=np.array([-v[1],v[0]])
        n*=np.sign(n@(p-corn.mean(0)))
        along=(pts-p)@v/np.linalg.norm(p-q)
        ok=(abs((pts-p)@n)<2.2)&(along>.08)&(along<.92)
        if ok.sum()>4:lines.append(pts[ok]+OFF[j]+.45*n)
        else:lines.append(np.linspace(p,q,10)+OFF[j])
    return lines
def estimate(ims,center=FACE,basis=np.eye(3)):
    contours={j:c for j,im in enumerate(ims) if (c:=segment(im,j,center,basis)) is not None}
    if len(contours)<2:
        # A white rail can merge with the background. Include enclosed aluminium
        # contours and use the same threshold grid for both calibrated views.
        contours={j:c for j,im in enumerate(ims) if (c:=segment(im,j,center,basis,inner=True)) is not None}
    if len(contours)<2:return
    def err(z):
        corners=center+z[:3]+Rot.from_rotvec(z[3:]).apply(CORNERS@basis.T)
        residual=[]
        for j,lines in contours.items():
            pp=project(corners,j)
            for p,q,cloud in zip(pp,np.roll(pp,-1,axis=0),lines):
                v=(q-p)/np.linalg.norm(p-q)
                residual.extend((cloud-p)@np.array([-v[1],v[0]]))
        return np.array(residual)
    res=least_squares(err,np.zeros(6),loss='soft_l1',f_scale=1.)
    return center+res.x[:3],Rot.from_rotvec(res.x[3:]).as_matrix()@basis,list(contours),np.median(abs(res.fun))
def tilt(r):return np.rad2deg(np.arccos(np.clip(r[2,2],-1,1)))
if __name__=='__main__':
    rows=[]
    for f in sorted(Path('frames').glob('grip*.npz')):
        pack=np.load(f);obs=estimate([pack['im%d'%j] for j in range(3)])
        x,R=pack['x'],pack['R']
        row=dict(seed=int(f.stem[4:]),tilt=tilt(R))
        if obs is not None:
            e,S,views,res=obs
            row.update(views=views,median_px=res,xyz=e.tolist(),Rot=S.tolist(),tilt_error=tilt(S.T@R),offset_error_mm=np.linalg.norm(e-x)*1000)
        rows.append(row)
    Path('alignment.json').write_text(json.dumps(rows,indent=2))
    print(len(rows),sum('Rot' in r for r in rows))
    for k in ['tilt','tilt_error','offset_error_mm','median_px']:
        print(k,np.percentile([r[k] for r in rows if k in r],[50,90,100]))

