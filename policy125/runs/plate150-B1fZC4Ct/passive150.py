from level import *
from multiprocessing import Pool
def trial(row):
 c=episode(row['seed']);b=Bench(c,contact_hz=24000)
 try:
    held=b.grip()
    b.goal=predict(np.array(row['xyz']),np.array(row['Rot']))
    for k in range(160):b.advance()
    b.base=b.d.time;b.place_ball(0)
    z=[];xy=[];at=None;delay=None;time_to_plane=None
    for t in range(int((c['delay']+1.6)/.008)):
        s=b.advance()
        if not b.impacts:continue
        rel=s['R'].T@(s['ball'][:3]-s['x'])
        if at is None:at=b.impacts[0]
        if len(b.impacts)>=2:
            delay=b.impacts[1]-at;time_to_plane=delay;break
        if rel[2]<.020 and b.ball.qvel[2]<0 and b.d.time-at>.040:
            time_to_plane=b.d.time-at;break
        z.append(s['ball'][2]-s['x'][2]-.020)
        xy.append(rel[:2].tolist())
    return dict(seed=c['seed'],height=c['height'],h=max(z) if z else None,held=held and b.supported(),delay=delay,plane=time_to_plane,xy=xy[0] if xy else None,xy2=xy[-1] if xy else None)
 finally:b.close()
if __name__=='__main__':
 with Pool(6) as pool, open('passive150.jsonl','w') as f:
    for r in pool.imap(trial,json.load(open('alignment.json'))):print(json.dumps(r,default=float),file=f,flush=True)
 a=[json.loads(line) for line in open('passive150.jsonl')]
 for rows in [a,[r for r in a if r['height']<.40],[r for r in a if r['height']>=.40]]:
    print('n',len(rows),'hold',sum(r['held'] for r in rows),'first',sum(r['h']!=None for r in rows),'second',sum(r['delay']!=None for r in rows))
    for k in ['h','plane','delay']:print(k,np.round(np.percentile([r[k] for r in rows if r[k]!=None],[0,10,50,90,100]),3))
