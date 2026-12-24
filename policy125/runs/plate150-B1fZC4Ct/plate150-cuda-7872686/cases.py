from winter150 import episode
import numpy as np
from pathlib import Path
out=Path(__file__).parent
np.save(out/'val.npy',np.array([np.r_[i%40,c["delay"],c["height"],c["xy"],c["velocity"],c["spin"],c["phase"],c["e"],np.ravel(c["field"]),c["mu"],c["torsion"],c["response"],c["drag"],c["exposure_ms"],c["camera_ms"],c["gamma"],np.ravel(c["wb"]),c["gain"],c["jitter"],c["drop"],c["phase_camera"]] for i in range(80000,80400) for c in [episode(i)]]))
