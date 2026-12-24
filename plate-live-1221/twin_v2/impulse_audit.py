from inverse import *
import inverse,inspect
exec(inspect.getsource(data).replace(' qs='," m=np.load(root/('mount'+tag+'.npz'))\n qs=").replace("a['off']","m['off']").replace("a['B']","m['B']"))
rows=[]
for tag in tags:
 omega_old=None
 for i,(vi,vo,u,n,mu,spin,l) in enumerate(data(tag)):
  P=np.eye(3)-np.outer(n,n)
  dv=P@(vo-vi);s=P@(vi-u)
  if omega_old is not None:
   slip=s+.02*np.cross(n,omega_old)
   edge=np.max(abs(l[:2]))>.065
   rows.append((tag,edge,dv,s,slip))
   print(tag,i+1,edge,'dv',dv[:2].round(3),'slip',slip[:2].round(3))
  omega_old=np.cross(n,vo-u)/.02
for edge in [False,True]:
 a=[r for r in rows if not r[1] or edge]
 tags0,dummy,dv,s,slip=map(np.array,zip(*a))
 for x in (s,slip):
  for gain in [0,.032,.2,.4,None]:
   preds=[]
   for j,tag in enumerate(tags0):
    m=tags0!=tag
    k=gain if gain!=None else np.clip(-np.sum(dv[m]*x[m])/np.sum(x[m]**2),0,.4)
    preds.append(np.linalg.norm(dv[j]+k*x[j]))
   print(edge,len(a),'spin',x is slip,gain,np.round(np.array([np.median(preds),np.mean(preds)])*1000,1))

