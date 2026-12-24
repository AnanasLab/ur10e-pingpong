import torch,ultralytics,cv2
from ultralytics import YOLO
print(torch.__version__,ultralytics.__version__,cv2.__version__,torch.cuda.is_available())
model=YOLO('yolo11n.pt')
import numpy as np
for _ in range(3):
 r=model.predict([np.zeros((320,320,3),dtype='uint8')]*3,imgsz=320,device=0,half=True,verbose=False,rect=False)
print(r[0].speed)
