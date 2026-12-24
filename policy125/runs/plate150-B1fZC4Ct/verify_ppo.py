from level import *
import torch
b=Bench(episode(999))
print('test',b.grip(),b.goal,b.d.time,b.support[-1])
print(torch.cuda.get_device_name(0))
b.close()
