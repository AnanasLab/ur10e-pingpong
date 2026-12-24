from pathlib import Path
import csv,numpy as np,pickle
folder=Path('twin_v2/real_yolo/calibration')
rows=list(csv.DictReader(open(folder.parent/'split.csv')))
def samples(group):
 return sum([pickle.load(open(folder/(r['session']+'.pkl'),'rb')) for r in rows if r['group']==group],[])
if __name__=='__main__':
 for group in ['train','val']:
  S=samples(group)
  for key in ['all']+sorted(set(r[0] for r in S)):
   s=[r for r in S if r[0]==key or key=='all']
   e=np.array([np.r_[p[4]-r[1:3]+[.1,-.98],p[3]-r[0],raw-r[1:3]+[.1,-.98]] for n,r,tm,start,buf,raw,F,p in s])*1e3
   print(group,key[11:15] or key,len(e),np.round(np.median(e,0),1),np.round(np.percentile(np.linalg.norm(e[:,:2],axis=1),[50,95]),1))

