from pathlib import Path
import numpy as np,json,sys
d=Path(sys.argv[1])
a=list(map(json.loads,open(d/'traces.jsonl')))
for tag,mode in [('post','wrist'),('later','wrist'),('post','high')]:
 folder=d/(tag+'-'+mode)
 rows=[r for r in a if r['tag']==tag and r['mode']==mode]
 crosses=json.load(open(folder/'misses.json'))
 per={r['seed']:r for r in crosses}
 group=[]
 for r in rows:
  seed=r['seed'];miss=per.get(seed)
  tr=np.load(folder/(str(seed)+'.npz'))
  t=tr['series'];c=tr['cmd']
  for j,(k,time) in enumerate(r['hits_at']):
   if j>=10:break
   prior=t[max(k-1,0)];exit=t[min(k+1,len(t)-1)]
   xx=c[c[:,0]<time-.1]
   if not len(xx):continue
   cmd=xx[-1]
   if abs(cmd[0]+cmd[5]-time)>.08:continue
   if exit[6]<.8:continue
   dr=exit[1:3]+exit[4:6]*(2*exit[6]/9.81)
   rec=dict(seed=seed,n=j+1,r=np.linalg.norm(t[k,13:15]),hit=t[k,1:3],center=t[k,7:9],predict=cmd[1:3],normal=prior[10:12],armv=prior[16:19],want=cmd[16:18],cmdmid=cmd[18],lim=cmd[13],out=exit[4:7],inc=prior[4:7],dr=dr,spin=prior[25:28],launch=t[k,9],within=abs(cmd[1:3]-t[k,1:3]),fall=False)
   if miss and miss['postflight'] and abs(miss['time']-miss['postflight']-t[k,0])<.009 and miss['postflight']>.24:rec.update(fall=True,axis=miss['axis'],lost=miss['rel'])
   group.append(rec)
 print(tag,mode,len(group))
 for ind in [1,0]:
  b=[r for r in group if r['fall'] and r['axis']==ind]
  if not b:continue
  direc=np.sign([r['lost'][ind] for r in b])
  print('axis',ind,len(b),'toward miss direction:')
  for key,f in [('hit',1000),('center',1000),('predict',1000),('dr',1000),('normal',57.3),('want',57.3),('inc',1),('out',1),('armv',1)]:
   v=np.array([r[key][ind] for r in b])*direc
   print(key,round(float(np.median(v))*f,2),sum(v>0),end=' | ')
  print('j6min',sum(r['lim']<1e-8 for r in b))
  if tag=='post' and mode=='wrist':
   for r in b[:4]:
    print(r['seed'],r['n'],*[round(r[k][ind]*f,2) for k,f in [('hit',1000),('center',1000),('normal',57.3),('want',57.3),('inc',1),('out',1),('dr',1000),('lost',1000)]])
 for cut in [1,6]:
  b=[r for r in group if r['n']==cut]
  print('n',cut,len(b),'medxy',np.round(np.median([[abs(r['hit'][1])*1000,abs(r['center'][1])*1000,r['r']*1000,r['armv'][2],r['within'][1]*1000] for r in b],0),3))

