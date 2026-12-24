from pathlib import Path
for name in ['sim','measure']:
 p=Path(name+'.cu')
 s=p.read_text().replace('struct S {','#include "band.h"\nstruct S {\n Band band[12]; float power[8];')
 s=s.replace(' a.force2=a.moment2=a.j2=0;', ''' for(int i=0;i<12;i++)a.band[i]={};
 for(int i=0;i<8;i++)a.power[i]=0;
 a.force2=a.moment2=a.j2=0;''')
 s=s.replace(' a.samples++;a.moment2', ''' // Spectral loss acts on simulated feedback, never on control signals.
 float bands[8]={};
 #pragma unroll
 for(int i=0;i<3;i++)bands[i]=sq(a.band[i].step(prod(m+75+6*i,qa)));
 bands[3]=sq(a.band[3].step(mom.x))+sq(a.band[4].step(mom.y))+sq(a.band[5].step(mom.z));
 bands[4]=sq(a.band[6].step(force.x))+sq(a.band[7].step(force.y))+sq(a.band[8].step(force.z));
 bands[5]=sq(a.band[9].step(qa[3]));
 bands[6]=sq(a.band[10].step(acc.z));
 bands[7]=sq(a.band[11].step(qa[1]));
 #pragma unroll
 for(int i=0;i<8;i++)a.power[i]+=bands[i];
 float vib=.35f*(bands[0]+bands[1]+bands[2])+.35f*bands[3]+.05f*bands[4]+.75f*bands[5];
 reward-=.012f*vib;
 a.samples++;a.moment2''')
 s=s.replace('stats+i*26','stats+i*34').replace('row[25]=a.par[1];','row[25]=a.par[1];for(int c=0;c<8;c++)row[26+c]=sqrtf(a.power[c]*k);')
 assert s.count('a.power')==3
 p.write_text(s)
for name in ['cudaenv.py','measure_env.py']:
 p=Path(name);p.write_text(p.read_text().replace('alloc(26)','alloc(34)'))
p=Path('train_cuda.py')
s=p.read_text().replace('seed=1222631','seed=1222791').replace('edge130_v6','vibration_v7').replace('warm_end=deadline-1740','warm_end=time.time()+60')
s=s.replace("score=result['mean']+5", """levels=np.median(a[a[:,1]>=10,26:34],axis=0)
    result.update(band=levels.tolist())
    score=result['mean']-4*float(levels[3])-2*float(levels[1])+5""")
s=s.replace("while time.time()<deadline and not Path('finish').exists():","""while time.time()<deadline and not Path('finish').exists():""")
p.write_text(s)
p=Path('measure.py')
s=p.read_text().replace('[(.4,.8),(0,0),(.4,0),(0,.8),(.4,.5),(0,.5)]','[(.4,.8)]').replace('moment_force_jerk=', 'band=np.median(a[a[:,1]>=10,26:34],0).tolist(),moment_force_jerk=')
p.write_text(s)
