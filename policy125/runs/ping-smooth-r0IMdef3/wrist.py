import learn,torch
learn.HEIGHT=1.5
with torch.cuda.stream(torch.cuda.Stream()):
 for name,w in [('wfirm',.016),('wbase',0.)]:
    learn.learn(name,w,24576,32)
