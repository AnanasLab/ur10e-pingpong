from left_reader import *
from vision import Reader
reader=Reader('/det/vision.pt','cuda')
for j in [5,10,17,40,60,99]:
 im=cv.imread(f'twin_v2/select_v8/cache/1_{j:04}.png')[:,:,::-1]
 imgs=[im[:240,:240],im,im]
 b,ok,raw=detect_ball(reader,imgs,[0.,0.,0.])
 ref=reader.batch(imgs)[0][:,0]
 np.testing.assert_allclose(raw,ref,atol=.002)
print('raw inference parity OK')
