from pathlib import Path
def edit(path,*pairs):
 p=Path(path);s=p.read_text()
 for a,b in pairs:
    assert s.count(a)==1,(path,a,s.count(a))
    s=s.replace(a,b)
 p.write_text(s)
def segment(path,start,end):
 text=Path(path).read_text()
 return text[text.index(start):text.index(end,text.index(start))]
edit('sim.cu',
(segment('sim.cu','__host__ __device__ inline float height_score','D void flight('),'''__host__ __device__ inline float height_score(float z){
 // Linear interpolation between the requested knots (metres).
 if(z<.10f)return 5.f*fmaxf(0.f,z);
 if(z<.20f)return .5f+15.f*(z-.10f);
 if(z<.25f)return 2.f+60.f*(z-.20f);
 if(z<.30f)return 5.f+20.f*(z-.25f);
 if(z<.35f)return 6.f+10.f*(z-.30f);
 if(z<.40f)return 6.5f+6.f*(z-.35f);
 if(z<.50f)return 6.8f+2.f*(z-.40f);
 return 7.f;
}
__host__ __device__ inline float apex_reward(float z,float previous,int prior,int good){
 const bool pass=z>=.25f;
 const bool streak=pass && prior>0 && previous>=.25f;
 const bool finished=pass && prior==9 && good==9;
 return height_score(z)+(streak?2.f:0.f)+(finished?10.f:0.f);
}
extern "C" float probe_apex(float z,float previous,int prior,int good){
 return apex_reward(z,previous,prior,good);
}
'''),
('''      float z=a.peak,accuracy=height_score(z);
      reward+=apex_reward(accuracy,a.previous,a.nb==0);''','''      float z=a.peak;
      reward+=apex_reward(z,a.previous,a.nb,a.good);'''),
('a.previous=accuracy;','a.previous=z;'))
edit('roll_min25.py',
(segment('roll_min25.py','def score_height(z):','def rollout(job):'),'''def score_height(z):
    return float(np.interp(z,[0.,.10,.20,.25,.30,.35,.40,.50],[0.,.5,2.,5.,6.,6.5,6.8,7.]))
def apex_reward(heights):
    z=heights[-1]
    streak=len(heights)>1 and z>=.25 and heights[-2]>=.25
    finished=len(heights)==10 and min(heights)>=.25
    return score_height(z)+2.*streak+10.*finished
'''),
('reward+=apex_reward(peak,Z[-2] if len(Z)>1 else None)','reward+=apex_reward(Z)'))
Path('roll_min25.py').rename('roll_streak.py')
edit('evaluate_full.py',('from roll_min25 import rollout','from roll_streak import rollout'))
edit('train_cuda.py',
 ('discount=.997*(1-TR[i,:,3])','continuing=1-TR[i,:,3]  # gamma=1. Zero bootstrap at terminal transitions only.'),
 ('discount*(v+.985*g)','continuing*(v+.985*g)'),
 ("objective='apex_min_25cm'", "objective='height_streak',gamma=1.,gae_lambda=.985"),
 ('check(0)\nwhile','save("initial",0)\ncheck(0)\nwhile'))
edit('launch',('plate150-min25-6313042','plate150-streak-7404270'))

