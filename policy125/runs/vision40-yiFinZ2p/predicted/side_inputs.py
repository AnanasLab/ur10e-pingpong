"""Mirror only the exposed rubber on the same held-out episodes. No fitting here."""
from pathlib import Path
import numpy as np
from pose import predict
import sys
if __name__=='__main__':
    if sys.argv[1]=='flip':
        d=dict(np.load('../traj.npz'))
        assert np.isin(d['side'],[0,1]).all()
        d['side']=1-d['side']
        np.savez('traj.npz',**d)
    elif sys.argv[1]=='predict':
        data=dict(np.load('eval/features.npz'))
        model=dict(np.load('pose.npz'))
        d=dict(np.load('eval/results.npz'))
        assert np.array_equal(data['ids'],np.arange(2120,2712))
        assert (d['stats'][d['empty'],:,9]>=.5).all()
        x=data['X'][:,model['views'],0 if model['binary'] else 1,:].reshape(len(data['Y']),-1)
        pred=predict(x,model)
        assert np.isfinite(pred).all()
        np.savez_compressed('eval/all.npz',selected=pred,**{k:v for k,v in data.items() if k!='X'})
