import csv
exec(open('stats.py').read().split('x,w,c,b=load')[0].replace("run%d","same%d"))
x,w,c,b=load(1000)
assert np.array_equal(np.load('ref.npy')[:1000,1],np.minimum(b,100))
print(b.mean(),sum(b==1000),w[:,73].sum(),np.unique(b[b<1000],return_counts=True))
sp=np.linalg.norm(c[:,0,4:6],axis=1)
for l,h in [(0,.15),(.15,.25),(.25,2)]:
 j=(sp>=l)&(sp<h)
 print(l,j.sum(),sum(j&(b==0)),sum(j&(b<1000)))
print('late')
for i in np.where((b>=10)&(b<1000))[0]:
 print(i,b[i],x[i,24],c[i,int(x[i,14])-1].round(3),w[i,72]-w[i,80])
print('zero active contacts',np.unique(x[b==0,14],return_counts=True))
print('phase P95',q(w[b==1000,64:72])[-1])
print('maxima in first5', (w[:,2]<5).sum(),(w[:,34]<5).sum())
print('z25',x[:,2].sum()/b.sum(),'late e',sum((x[:,24]<.82)&(b>=10)),sum(b>=10))
with open('episodes.csv','w') as f:
 writer=csv.writer(f);writer.writerow('id,bounces,cap_reached,fall,e_base,drop_cm,passive_xy_speed_m_s,last_contact_x_mm,last_contact_y_mm,last_contact_rim,peak_Nm,peak_N,peak_Nm_after_hit,peak_N_after_hit'.split(','))
 for i in range(1000):
  t=c[i,int(x[i,14])-1];writer.writerow([i,b[i],int(b[i]==1000),int(w[i,73]),round(float(x[i,24]),4),round(float(w[i,74]*100),2),round(float(sp[i]),4),round(float(t[1]*1000),2),round(float(t[2]*1000),2),int(t[3]),*x[i,34:36].round(3),int(w[i,2]),int(w[i,34])])
z=np.load('run100.npz')
for k in [0,1]:
 d=z['w'][:,32*k:32*k+32];p=d[:,31];v=z['w'][:,100:].reshape(len(d),-1,10);idx=d[:,3].astype(int)
 prev=v[np.arange(len(d)),np.maximum(idx-1,0)]
 j=p>=np.percentile(p,95)
 print(k,'after 1-4',sum(j&(d[:,2]<5)),'outside50',sum(j&(abs(prev[:,1:3]).max(1)>.05)),'rim',sum(j&(prev[:,3]>0)),'prev xy speed',q(np.linalg.norm(prev[j,4:6],axis=1)),'qa2',q(d[j,13]),'v2',q(d[j,25]),'brake',sum(j&(d[:,13]*d[:,25]<0)))
