"""Offline inference, using either a saved synchronized example or an explicit NPZ triplet."""
import argparse
from pathlib import Path
import numpy as np,cv2 as cv,json
from vision import Reader,infer_pose,KEYS,WINDOWS,SIZES
def frames_from_archive(name):
    with np.load(name,allow_pickle=False) as d:
        return {key:(float(d[key+'_s']),d[key]) for key in KEYS if key in d}
def main():
    ap=argparse.ArgumentParser(description="Offline 3-camera ball detection, with optional tool calibration.")
    ap.add_argument('input',help='NPZ with RGB arrays wrist/left/right and timestamp arrays wrist_s/left_s/right_s.')
    ap.add_argument('--calibration',action='store_true',help='Only when static at arm.json pose and no ball')
    ap.add_argument('--device',default='cpu')
    args=ap.parse_args()
    root=Path(__file__).resolve().parent
    m=Reader(root/'vision.pt',args.device)
    obs=m.read(frames_from_archive(args.input),pad=args.calibration)
    out={'cameras':{k:{z:v for z,v in row.items() if z!='mask'} for k,row in obs.items()}}
    if args.calibration:
        y=infer_pose([obs.get(k,{}).get('mask') for k in KEYS],root/'pose.npz')
        # No imputation when a required mask is absent.
        out['calibration']=None if y is None else {k:v.tolist() for k,v in y.items()}
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
