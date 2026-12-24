import torch
@torch.inference_mode()
def infer(src):
 a=torch.from_numpy(np.stack([cv.resize(x,(384,384)) for x in src])).cuda().permute(0,3,1,2).half()/255
 p=net.model(a)[0]
 _,idx=p[:,4].topk(64,dim=-1)
 idx[:,0]=p[:,4].argmax(-1)
 b=p[:,:5].transpose(1,2).gather(1,idx[:,:,None].expand(-1,-1,5)).float().cpu().numpy()
 b[:,:,:4]*=np.array([len(x)/384 for x in src])[:,None,None]
 return b

