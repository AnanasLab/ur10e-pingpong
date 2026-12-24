import numpy as np,csv,glob
b=np.load("0_80_100_0_0.npy").astype(float)
with open("results.csv","w") as f:
 w=csv.writer(f)
 w.writerow("model ms gain freq width mean n10 n100 clean shared fftJ4 fftJ2 fftM fftZ near6M near765M hiM mainM bandM bandF p95M p95F p95J4 maxM maxF maxJ4 ci95pp".split())
 for p in sorted(glob.glob('[01]_*.npy')):
  a=np.load(p).astype(float)
  i=(a[:,1]==100)&(b[:,1]==100)
  assert np.isfinite(a[i]).all()
  def rel(j):return round(100*np.median(a[i,j]/b[i,j]-1),3) if i.any() else ''
  def pk(j,q):return round(100*(np.percentile(a[:,j],q)/np.percentile(b[:,j],q)-1),3)
  d=(a[:,1]==100)*1.-(b[:,1]==100)
  w.writerow(p[:-4].split('_')+[round(a[:,1].mean(),3),sum(a[:,1]>=10),sum(a[:,1]==100),sum((a[:,1]==100)&(a[:,23]==0)),sum(i)]+[rel(j) for j in (37,38,39,40,43,47,51,55,29,30)]+[pk(j,q) for q in (95,100) for j in (34,35,36)]+[round(196*d.std(ddof=1)/np.sqrt(len(d)),3)])
