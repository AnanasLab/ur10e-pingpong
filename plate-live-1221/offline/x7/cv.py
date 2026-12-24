from audit import *
def build(a):
 t,at,y,x,w,de,h,age,eta,v=a[:,:10].T
 good=(abs(de)<.04)&(age>.065)&(eta>0)&(abs(x)<.16)
 return np.array([solve(a[k,10:],(y-x)[k],25) for k in (good&(h<.27),good&(h>=.18))])
def apply(a,b):
 t,at,y,x,w,de,h,age,eta,v=a[:,:10].T
 u=np.clip((h-.18)/.09,0,1)
 l,r=a[:,10:]@b.T if False else (a[:,10:]@b.T).T
 return np.clip(l+u*(r-l),-.04,.04)*np.clip((age-.06)/.065,0,1)*np.clip(h/.06,0,1)*np.clip((.19-abs(x))/.04,0,1)
leads=[10,50,100,150,200,250,300,350,400]
data={i:np.load(f'data{i}.npy') for i in leads}
A=np.vstack(list(data.values()))
if __name__=='__main__':
 B={tag:build(A[A[:,0]!=tag]) for tag in set(A[:,0])}
 keep=A[:,0]<1797964889
 frozen=build(A[keep])
 np.save('coeff.npy',frozen)
 for i,a in data.items():
  t,at,y,x,w,de,h,age,eta,v=a[:,:10].T
  pred=x.copy()
  for tag in set(t):
   k=t==tag;pred[k]+=apply(a[k],B[tag])
  print(i,stats(x-y),stats(pred-y))
  if i==150:
   print('tags',len(set(t)))
   print('wrist',stats((x-w)[np.isfinite(w)]),stats((pred-w)[np.isfinite(w)]))
   k=t>=1797964889
   print('held',stats((x-y)[k]),stats((x+apply(a,frozen)-y)[k]))
   print('6039',np.c_[at,x,y,pred,x+apply(a,frozen)][t==1797966039][-3:].round(4))
   print('files',sum(np.median(abs(x[t==g]-y[t==g]))>np.median(abs(pred[t==g]-y[t==g])) for g in set(t)))
   print('top errors',np.c_[t%10000,at,x,y,pred,w][np.argsort(-abs(pred-y))[:7]].round(4))
   np.savetxt('paired.csv',np.c_[t,at,y,x,pred,w],fmt=['%d']+['%.6f']*5,delimiter=',',header='series_prefix,t_s,reference_m,old_m,new_leave_series_out_m,wrist_m',comments='')

