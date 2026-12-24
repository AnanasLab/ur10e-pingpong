from pathlib import Path
def edit(path,*pairs):
 p=Path(path);s=p.read_text()
 for a,b in pairs:
    assert s.count(a)==1,(path,a,s.count(a))
    s=s.replace(a,b)
 p.write_text(s)
edit('sim.cu',
('D void flight(','''// Credit one completed apex. Never integrate time above the target.
__host__ __device__ inline float height_score(float z){
 const float x=fminf(1.f,fmaxf(0.f,z*4.f));
 const float x2=x*x;
 return x2*x2*x2*(7.f-6.f*x);
}
__host__ __device__ inline float apex_reward(float score,float previous,bool first){
 // Former peak budget: 1.20 for launch + 1.80 + 0.85 for height.
 return 3.85f*score-.35f+score*(first?1.f:2.f+1.25f*previous);
}
extern "C" float probe_apex(float z,float previous,int first){
 return apex_reward(height_score(z),height_score(previous),first!=0);
}
D void flight('''),
('reward+=1.2f*bell((z-2.47f)/.48f)-.36f*','reward-=.36f*'),
('''      float z=a.peak,accuracy=bell((z-.30f)/.07f);
      reward+=1.8f*bell((z-.30f)/.055f)+.85f*fminf(1,z/.30f)-.35f;
      reward+=accuracy*(a.nb==0?1:2)+(a.nb>0?1.25f*a.previous*accuracy:0);''','''      float z=a.peak,accuracy=height_score(z);
      reward+=apex_reward(accuracy,a.previous,a.nb==0);'''),
('if(z>=.25f&&z<=.35f)','if(z>=.25f)'),
('a.steps>=365','a.steps>=600'),('end>a.par[1]+8.2f','end>a.par[1]+11.0f'))
edit('cudaenv.py',('band=int(a[:,3].sum())','ten_ge25=int(a[:,3].sum())'),('range(104)','range(140)'))
edit('train_cuda.py',("net=network('cpu_at_launch.npz')","net=network('start.npz')"),("start='cpu_at_launch'","start='start.npz',objective='apex_min_25cm',parent=json.load(open('selected.json'))['source']"),("range(52)","range(70)"),("score=result['band'],result['ten'],result['good'],result['ret']","""h=val.heights.cpu().numpy()
    assert result['ten_ge25']==int(((a[:,1]==10)&(h.min(1)>=.25)).sum())
    result.update(old_band=int(((a[:,1]==10)&(h.min(1)>=.25)&(h.max(1)<=.35)).sum()),
                  median_cm=float(np.median(h[h>0])*100),p95_cm=float(np.percentile(h[h>0],95)*100),
                  max_cm=float(h.max()*100),horizon_count=int((a[:,7]>=600).sum()))
    score=result['ten_ge25'],result['ten'],result['good'],result['ret']"""))
edit('launch',('plate150-cuda-7872686','plate150-min25-6313042'))
edit('roll_min25.py',('reward+=1.2*np.exp(-((vz-2.47)/.48)**2)-.36*','reward-=.36*'),
('''                        reward+=1.8*np.exp(-((peak-.30)/.055)**2)+.85*min(1,peak/.30)-.35
                        # Pay for actual continuation within the target height band.
                        accuracy=np.exp(-((peak-.30)/.07)**2)
                        reward+=accuracy*(1.0 if len(Z)==1 else 2.0)
                        if len(Z)>1:
                            reward+=1.25*np.exp(-((Z[-2]-.30)/.07)**2)*accuracy''','''                        reward+=apex_reward(peak,Z[-2] if len(Z)>1 else None)'''),
('def rollout(job):','''def score_height(z):
    u=min(1.,max(0.,z*4.))
    return u**6*(7.-6.*u)
def apex_reward(z,previous):
    s=score_height(z)
    return 3.85*s-.35+s*(1. if previous is None else 2.+1.25*score_height(previous))
def rollout(job):'''))
edit('evaluate_full.py',('import holdout as h','import holdout as h\nfrom roll_min25 import rollout'),('h.rollout((seed,z,0.,365,True))','rollout((seed,z,0.,600,True))'),('s=h.describe(rows)','''s=h.describe(rows)
    s['old_band']=s.pop('band')
    s['old_three_band']=s.pop('three_band')
    s['old_good']=s.pop('good')
    heights=[r['heights'] for r in rows]
    samples=np.array([v for hts in heights for v in hts])
    s.update(ten_ge25=sum(len(x)>=10 and min(x[:10])>=.25 for x in heights),
             good=sum(v>=.25 for x in heights for v in x)/n,
             median_cm=float(np.median(samples)*100),p95_cm=float(np.percentile(samples,95)*100),
             max_cm=float(samples.max()*100),horizon_count=sum(x['end']=='horizon' for x in rows))'''))

