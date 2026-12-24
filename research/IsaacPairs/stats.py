from pathlib import Path
import csv, random, statistics as st, math,json
root=Path(__file__).parent
rows={}
for line in csv.DictReader(open(root/'summary.csv')):
 d={k:float(v) if v else None for k,v in line.items()}
 rows.setdefault(int(d['pair']),{})[int(d['ms'])]=d
pairs=[(v[80],v[90]) for v in rows.values()]
for a,b in pairs:
 assert all(a[k]==b[k] for k in 'pair tag x_m y_m z_m vx vy vz spin_x spin_y spin_z mu e'.split())
def stat(p,key,med=True):
 x=[a[key] for a,b in p];y=[b[key] for a,b in p];z=[j-i for i,j in zip(x,y)]
 F=st.median if med else st.mean
 rng=random.Random(67)
 boot=sorted(F(rng.choices(z,k=len(z))) for i in range(5000))
 return [F(x),F(y),F(z),boot[125],boot[4874],sum(v<0 for v in z),sum(v>0 for v in z)]
def full(p,n):
 return [(a,b) for a,b in p if min(a['n'],b['n'])>=n]
if __name__=='__main__':
 print('pairs',len(pairs))
 for k in (1,10,25,50,75,100):
  d=[(a['n']>=k,b['n']>=k) for a,b in pairs]
  print(k,[sum(r[j] for r in d) for j in (0,1)],'only80',d.count((True,False)),'only90',d.count((False,True)))
 print('counts',stat(pairs,'n',False))
 for k in ['first10_spread_mm','spread_mm','bias_mm','r95_mm','min_edge_mm','rms_mm','h_med_cm','h_min_cm','under25']:
  print(k,[round(v,3) for v in stat(full(pairs,10 if 'first' in k else 100),k)])
 for t in (6126,6200,6313,6352):
  p=[(a,b)for a,b in pairs if a['tag']==t];u=full(p,100)
  print(t,len(p),[sum(r[j]['n']==100 for r in p) for j in (0,1)],len(u),[round(v,2) for v in stat(u,'spread_mm')] if u else [])
