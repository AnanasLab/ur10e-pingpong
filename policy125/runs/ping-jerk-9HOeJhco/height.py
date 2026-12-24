import learn,torch,sys
learn.HEIGHT=1.5
with torch.cuda.stream(torch.cuda.Stream()):
 for name,w in [('hfirm',.016),('hbase',0.),('hsoft',.006)]:
    learn.learn(name,w,24576,32)
