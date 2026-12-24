from pathlib import Path
import numpy as np
root=Path(__file__).parent
tags=[6126,6200,6313,6352]
def group(file):
 a=np.genfromtxt(root/file,delimiter=',',names=True)
 return {(float(m),int(k)):a[(a['mu']==m)&(a['keep']==k)] for m,k in set(zip(a['mu'],a['keep']))}
D=group('mount_sweep.csv')
F=group('free_spin.csv')
def evals(a):
 good=~((a['run']==6126)&np.isin(a['hit'],[3,8]))
 err=np.hypot(a['x'],a['y'])
 return np.array([err.mean(),np.median(err),err[good].mean(),np.median(err[good]),np.mean(err[~good])])
for key,a in sorted(D.items()):
 if len(a)==20:print(key,evals(a).round(2))
for key,a in sorted(F.items()):
 if len(a)!=4:continue
 print('free',key,a['n'].astype(int),np.round(a['d2'],1),np.round([np.nanmedian(a[col]) for col in ['d2','e300','e600']],2))
def choose(groups,keys,metric):
 parts=[]
 for tag in tags:
  def score(key):
   a=groups[key];return metric(a[a['run']!=tag])
  key=min(keys,key=score);print(tag,key,end=' ')
  a=groups[key];parts.extend(a[a['run']==tag])
 return np.array(parts)
keys=[k for k,a in D.items() if k[1]==1 and len(a)==20]
if keys:
 cv=choose(D,keys,lambda x:evals(x)[2])
 print('cv interior',evals(cv))
keys=[k for k,a in F.items() if k[1]==2 and len(a)==4]
if keys:
 cv=choose(F,keys,lambda x:np.mean(x['d2']))
 print('cv free conditioned',cv['n'],cv['d2'],np.median(cv['d2']))

