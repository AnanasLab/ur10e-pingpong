import numpy as np, csv,sys
from pathlib import Path
def load(k):return np.load(k+'.npy').astype(float)
b=load('0_90_100_6.15_1')
o=load('0_80_100_0_0')
assert np.array_equal(load('v7')[:,1],b[:,1])
models={'v7_80':o,'v7_90':b}
for k in sys.argv[1:]:models[k]=load(k)
def ci(d):return round(196*d.std(ddof=1)/np.sqrt(len(d)),3)
with open('summary.csv','w') as f:
 w=csv.writer(f)
 w.writerow('name avg n10 n100 clean100 all25 edge_pct ref shared delta_pp ci95_pp j4 j2 base58 plateZ base6 base765 base8to15 base2 bandM bandF p95M p95F p95J4 maxM maxF maxJ4'.split())
 for k,a in models.items():
  for name,ref in list(models.items())[:2]+([('free_final',models['free_final'])] if k=='kl_final' else []):
   assert np.array_equal(a[:,[15,24,25]],ref[:,[15,24,25]])
   i=(a[:,1]==100)&(ref[:,1]==100)
   d=(a[:,1]==100)*1.-(ref[:,1]==100)
   def rel(j):return round(100*np.median(a[i,j]/ref[i,j]-1),3) if i.any() else ''
   def pk(j,q):return round(100*(np.percentile(a[:,j],q)/np.percentile(ref[:,j],q)-1),3)
   w.writerow([k,round(a[:,1].mean(),4),sum(a[:,1]>=10),sum(a[:,1]==100),sum((a[:,1]==100)&(a[:,23]==0)),int(a[:,3].sum()),round(100*a[:,23].sum()/a[:,16].sum(),4),name,sum(i),round(d.mean()*100,3),ci(d)]+[rel(j) for j in (37,38,39,40,43,47,51,55,29,30)]+[pk(j,q) for q in (95,100) for j in (34,35,36)])
