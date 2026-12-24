from pathlib import Path
src=Path('../sim.cu').read_text()
fn="""// Local impact on a 150 mm square. No change to termination or action limits.
__host__ __device__ inline float edge_cost(float x,float y){
 float side=fmaxf(fabsf(x),fabsf(y));
 float u=fminf(1.f,fmaxf(0.f,(side-.035f)/.040f));
 return u*u*(3.f-2.f*u);
}
extern "C" float probe_edge(float x,float y){return edge_cost(x,y);}
"""
key='reward+=.65f*bell(d/.044f);'
assert src.count(key)==1
Path('sim.cu').write_text(src.replace('__host__ __device__ inline float apex_reward',fn+'__host__ __device__ inline float apex_reward').replace(key,key+'\n          reward-=edge_cost(l.x,l.y);'))
