import numpy as np,cv2,json
from scipy.spatial.transform import Rotation as Rot
from pathlib import Path
CAMS=json.loads(Path('K60.json').read_text())
def project(p,j):
 c=CAMS[j];T=np.array(c['T'])
 return cv2.projectPoints(np.asarray((p-T[:3,3])@T[:3,:3],dtype=float),np.zeros(3),np.zeros(3),np.array(c['K']),np.array(c['D']))[0].reshape(-1,2)
if __name__=='__main__':
 from plate import FACE
 for j in range(3):print(project(FACE+np.array([[0,0,.32],[.071,.075,0],[-.071,-.075,0],[0,0,0]]),j))
