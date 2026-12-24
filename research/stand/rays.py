import numpy as np,json
import pyrealsense2 as rs
from pathlib import Path
cam=rs.intrinsics()
cam.width,cam.height=424,240
cam.ppx,cam.ppy=211.94607543945312,120.392578125
cam.fx,cam.fy=217.1462860107422,216.91464233398438
cam.model=rs.distortion.inverse_brown_conrady
cam.coeffs=[-0.05619479715824127,0.06154424324631691,-0.0007107119308784604,0.0008819008362479508,-0.020397767424583435]
lut=np.asarray([[rs.rs2_deproject_pixel_to_point(cam,[float(x),float(y)],1.0) for x in range(cam.width)] for y in range(cam.height)],np.float32)
print(cam,lut[141,334],(334-cam.ppx)/cam.fx)
np.save('rays.npy',lut)
