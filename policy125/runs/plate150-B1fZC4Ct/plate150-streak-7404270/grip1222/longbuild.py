from pathlib import Path
src=Path('sim.cu').read_text()
src=src.replace(' int tick,ct,',' float rimTime,edge,drift,prevZ,peakRad,lastV; int tick,ct,')
src=src.replace(' m+=int(c[0])*159;', ' m+=int(c[0])*159; a.rimTime=-1;a.edge=a.drift=a.prevZ=a.peakRad=a.lastV=0;')
src=src.replace(' a.tick=int(c[1]', ''' if(test){
  if(mode&1) a.face={{1,0,0},{0,1,0},{0,0,1}};
  if(mode&2) a.offset={};
  if(mode&4) a.w={};
  if(mode&8) c[8]=c[9]=c[10]=0;
 }
 a.tick=int(c[1]''').replace('if(rim){','if(rim&&!(mode&4)){ a.rimTime=a.nb;').replace('  V launch=local','  a.edge=fmaxf(fabsf(l.x),fabsf(l.y));a.prevZ=a.previous; V launch=local').replace('a.dx=launch+g*remain;', 'a.lastV=hypotf(launch.x,launch.y);a.dx=launch+g*remain;')
src=src.replace('a.nb>=10||a.steps>=600','a.nb>=cap||a.steps>=cap*70+600').replace('end>a.par[1]+11.0f','end>a.par[1]+cap*1.2f+11.0f')
src=src.replace('row[24]=a.par[14];', '''row[4]=a.rimTime;row[5]=a.edge;row[6]=a.previous;row[8]=a.lastV;
    row[16]=acosf(clip(a.face.z.z,-1,1))*57.29578f;row[17]=a.offset.len();row[18]=a.tangent;
    row[19]=a.par[49];row[20]=a.prevZ;
    V miss=actual(fk(m,a.q,a.v,true),a).B.local(a.x-actual(fk(m,a.q,a.v,true),a).p);
    row[21]=miss.x;row[22]=miss.y;row[23]=(a.nb>=cap)?2:(a.x.z<actual(fk(m,a.q,a.v,true),a).p.z-.078f?1:0);
    row[24]=a.par[14];''')
src=src.replace('__constant__ Tables C;', '''__constant__ Tables C;
__constant__ int mode,cap;
extern "C" int options(int m,int k){cudaMemcpyToSymbol(mode,&m,sizeof(int));return cudaMemcpyToSymbol(cap,&k,sizeof(int));}''')
Path('long.cu').write_text(src)
s=src.replace('#include <cuda_runtime.h>', '''#include <algorithm>
#include <cstring>
#define __constant__
#define __global__
#define __host__
#define __device__
#define __forceinline__ inline
#define rsqrtf(x) (1.f/sqrtf(x))
#define cudaMemcpyToSymbol(dst,src,sz) (memcpy(&dst,src,sz),0)
using namespace std;
using cudaStream_t=void*;
static thread_local int lane;''').replace('blockDim.x*blockIdx.x+threadIdx.x','lane')
s=s.split(' step<<<')[0]+''' for(lane=0;lane<n;lane++){
 step(n,s,mounts,cases,act,stats,heights,tr,seed,validation);
 pack(n,s,mounts,mem,x,start);
 }
 return 0;
}
'''
Path('long.cpp').write_text(s)
s=Path('cudaenv.py').read_text().replace('./sim.so','./long.so').replace("device='cuda'","device='cpu'").replace('return model.cuda()','return model').replace('t.cuda.current_stream().cuda_stream','None')
Path('hostenv.py').write_text(s)
