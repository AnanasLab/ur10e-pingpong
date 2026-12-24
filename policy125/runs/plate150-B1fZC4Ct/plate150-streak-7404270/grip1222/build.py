from pathlib import Path
import shutil,json
for file in ['sim.cu','cudaenv.py','train_cuda.py']:shutil.copy('../'+file,file)
p=Path('sim.cu')
s=p.read_text().replace(' V x,dx,w;',' V x,dx,w,offset; Axes face; float tangent;')
s=s.replace(' m+=int(c[0])*159;', ''' m+=int(c[0])*159;
 // Hidden physical grip, static over one episode. Retain original mounts in 25%.
 a.offset=get(m+48);a.face=axes(m+51);
 if(uni(r)<.75f){
   float phi=6.2831853f*uni(r), ang=.017453293f*uni(r)*2.75f;
   V axis={cosf(phi),sinf(phi),0};
   float cs=cosf(ang),sn=sinf(ang);
   auto tilt=[&](V v){return v*cs+axis.cross(v)*sn+axis*((1-cs)*axis.dot(v));};
   a.face={tilt({1,0,0}),tilt({0,1,0}),tilt({0,0,1})};
   a.offset={.006f*(2*uni(r)-1),.006f*(2*uni(r)-1),.005f*(2*uni(r)-1)};
 }
 a.tangent=uni(r)<.25f?C.contact[5]:.032f+.368f*uni(r);
 float lag=uni(r)<.8f?56.f+12.f*(uni(r)-.5f):0.f;
 for(int j=0;j<3;j++){
   c[49+j]=fmaxf(3.f,c[49+j]-lag);
   c[8+j]*=1.5f;
 }
 c[5]*=2.f;c[6]*=2.f;
 c[40]=.14f+.25f*uni(r);
''').replace('fminf(C.contact[5],','fminf(a.tangent,')
s=s.replace('D void init(S&a', '''D Pose actual(Rigid f,const S&a){
 V p=f.point(a.offset);return {p,f.vel(p),f.w,f.R.mat(a.face)};
}
D void init(S&a''').replace('fk(m,a.q,a.v,true).blade(m)','actual(fk(m,a.q,a.v,true),a)')
p.write_text(s)
p=Path('cudaenv.py');p.write_text(p.read_text().replace('fraction(.55)','fraction(.45)'))
p=Path('train_cuda.py');p.write_text(p.read_text().replace('seed=785563','seed=1222121').replace('lib,fit=settings()',"""lib,fit=settings()
sm=t.cuda.get_device_properties(0).multi_processor_count
print('MPS SM',sm,flush=True)
if sm>85:raise RuntimeError('MPS budget exceeded')""").replace('height_streak','grip_spin_streak').replace("score=result['ten_ge25'],result['ten']","score=result['ten'],result['ten_ge25']"))
Path('selected.json').write_text(json.dumps(dict(source='status2132gpu.npz')))

