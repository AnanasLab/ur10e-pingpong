import torch,numpy as np
z=torch.load('paired.pt',map_location='cpu',weights_only=True)
print(z['update'],z['steps'])
np.savez('paired.npz',**{k:v.numpy() for k,v in z['model'].items()})
