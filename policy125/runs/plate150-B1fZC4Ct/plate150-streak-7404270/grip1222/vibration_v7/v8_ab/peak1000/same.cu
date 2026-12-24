#define STRIDE (100+10*(CAP+4))
// Private simulator. Launch on PyTorch's current stream. One lane per independent world.
#include <cuda_runtime.h>
#include <math.h>
#define D __device__ __forceinline__
#define EACH for(int j=0;j<6;j++)
using U=unsigned;
struct V {float x,y,z;
 D V operator+(V v)const{return {x+v.x,y+v.y,z+v.z};}
 D V operator-(V v)const{return {x-v.x,y-v.y,z-v.z};}
 D V operator*(float a)const{return {x*a,y*a,z*a};}
 D float dot(V v)const{return x*v.x+y*v.y+z*v.z;}
 D float sq()const{return dot(*this);}
 D V cross(V v)const{return {y*v.z-z*v.y,z*v.x-x*v.z,x*v.y-y*v.x};}
 D V unit()const{return (*this)*rsqrtf(fmaxf(sq(),1.e-20f));}
 D float len()const{return sqrtf(sq());}
};
D V get(const float*a){return {a[0],a[1],a[2]};}
D float clip(float x,float a,float b){return fminf(b,fmaxf(a,x));}
D float sq(float x){return x*x;}
D float bell(float x){return expf(-x*x);}
D float mix(float a,float b,float u){return a+(b-a)*u;}
D float uni(U&r){r^=r<<13;r^=r>>17;r^=r<<5;return ((r>>8)+.5f)*5.960464478e-8f;}
D float norm(U&r){float a=uni(r),b=uni(r);return sqrtf(-2*logf(a))*cosf(6.2831853f*b);}
struct Axes {
 V x,y,z;
 D V apply(V v)const{return x*v.x+y*v.y+z*v.z;}
 D V local(V v)const{return {v.dot(x),v.dot(y),v.dot(z)};}
 D Axes mat(Axes m)const{return {apply(m.x),apply(m.y),apply(m.z)};}
};
D Axes axes(const float*a){return {get(a),get(a+3),get(a+6)};}
struct Pose {V p,v,w; Axes B;};
struct Rigid {
 Axes R; V shift,w,c;
 D V point(V p)const{return shift+R.apply(p);}
 D V vel(V p)const{return c+w.cross(p);}
 D Pose blade(const float*m)const{
    V p=point(get(m+48));return {p,vel(p),w,R.mat(axes(m+51))};
 }
};
// Product of exponentials using the calibrated axes and origins at the aligned pose.
D Rigid fk(const float*m,const float*q,const float*v,bool physical){
 Rigid f={{{1,0,0},{0,1,0},{0,0,1}},{},{},{}};
 #pragma unroll
 EACH{
    V a=get(m+30+3*j),o=get(m+12+3*j),b=f.R.apply(a),p=f.point(o);
    float d=q[j]-(physical?m[6+j]:0.f),s=sinf(d),k=1-cosf(d);
    f.w=f.w+b*v[j]; f.c=f.c+p.cross(b)*v[j];
    V h=b*k;
    f.R={f.R.x*(1-k)+h*a.x+b.cross(f.R.x)*s,
         f.R.y*(1-k)+h*a.y+b.cross(f.R.y)*s,
         f.R.z*(1-k)+h*a.z+b.cross(f.R.z)*s};
    f.shift=p-f.R.apply(o);
 }return f;
}
struct Packet {float ready,t; V p;int valid;};
struct Sample {V p;float t;};
struct History {
 Sample last,points[10];int count,fall,rising;float lastRise;
 V p,v,dest;float cross,incoming,stamp;
 Packet fifo[16];int read,write;
 Sample past[8];int hits;
};
#include "band.h"
__device__ float* waveform;
extern "C" int set_wave(float*x){return cudaMemcpyToSymbol(waveform,&x,sizeof(x));}
struct S {
 float z1[6],z2[6],loadpeak[3]; Band band[12]; float power[8];
 U rng;float par[76],bias[6];
 int tick,ct,active,steps,impacts,hits,good,nb,all,started;
 float q[6],v[6],ref[6],rv[6],cmd[6],prev[6],oldref[6],older[6],queue[6],applyTime;
 V x,dx,w,offset; Axes face; float tangent,spinCarry;
 float peak,level,lastHit,previous,first,firstV,sumH,ret,water;
 float qa[6]; V prevVel,prevAcc;
 float force2,moment2,j2,costs[8];int samples,blocked;
 float radiusSum,edgeCount,firstEdge,firstRadius,firstTenEdge,firstTenN,outer; History obs;
};
struct Tables{float cam[3][21],drive[13][3],lag[1000],contact[6];};
__constant__ Tables C;
__constant__ float cfg[9];
extern "C" int set_cfg(float*p){return cudaMemcpyToSymbol(cfg,p,9*sizeof(float));}
D float now(int k){return ceilf(k*(125.f/60.f)-.0001f)*.008f;}
D Pose actual(Rigid f,const S&a){
 V p=f.point(a.offset);return {p,f.vel(p),f.w,f.R.mat(a.face)};
}
D void init(S&a,const float*m,const float*test){
 U r=a.rng;float*c=a.par;
 if(test){for(int i=0;i<76;i++)c[i]=test[i];}
 else{
  c[0]=40+min(247,int(248*uni(r)));c[1]=2+8*uni(r);c[2]=.30f+.28f*uni(r);
  float l=.033f*sqrtf(uni(r)),phi=6.2831853f*uni(r);c[3]=l*cosf(phi);c[4]=l*sinf(phi);
  c[5]=.11f*(uni(r)-.5f);c[6]=.11f*(uni(r)-.5f);c[7]=.05f*uni(r)-.035f;
  int drive=min(12,int(13*uni(r)));
  for(int j=0;j<3;j++){
    c[8+j]=14*uni(r)-7;c[11+j]=6.2831853f*uni(r);c[42+j]=C.drive[drive][j];
    c[46+j]=(j==0?13.9345f:j==1?9.8249f:5.3518f)*(.8f+.4f*uni(r));
    c[49+j]=(j==0?70.f:j==1?67.3f:80.5f)+16*uni(r)-8;
    c[52+j]=.8f+.42f*uni(r);c[64+j]=.83f+.34f*uni(r);
    c[67+j]=.35f*uni(r);c[70+j]=.002f+.024f*uni(r);c[73+j]=.016f*uni(r);
  }
  for(int j=55;j<64;j++)c[j]=.86f+.28f*uni(r);
  c[14]=.8f+.1f*uni(r);for(int j=15;j<40;j++)c[j]=2*uni(r)-1;
  c[40]=.30f*(.7f+.6f*uni(r));c[41]=.0004f*(.7f+.6f*uni(r));c[45]=.09f+.044f*uni(r);
 }
 m+=int(c[0])*159;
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
 // Interior fit, k capped at sticking. Keep grip-level uncertainty.
 a.tangent=.30f+.10f*uni(r);
 a.spinCarry=.22f+.48f*uni(r);
 float lag=uni(r)<.8f?56.f+12.f*(uni(r)-.5f):0.f;
 for(int j=0;j<3;j++){
   c[49+j]=fmaxf(3.f,c[49+j]-lag);
   c[8+j]*=1.5f;
 }
 c[5]*=2.f;c[6]*=2.f;
 c[40]=.14f+.25f*uni(r);

 a.tick=int(c[1]*60)-9;a.ct=int(now(a.tick)*125+.5f);a.started=a.steps=a.impacts=a.hits=a.good=a.nb=a.samples=a.blocked=0;
 a.active=0;a.all=1;a.first=a.firstV=a.sumH=a.ret=a.previous=a.water=0;
 a.obs.count=a.obs.fall=a.obs.rising=a.obs.write=a.obs.read=a.obs.hits=0;
 a.obs.last.t=a.obs.lastRise=-1;a.obs.incoming=0;
 a.radiusSum=a.edgeCount=a.firstEdge=a.firstRadius=a.firstTenEdge=a.firstTenN=a.outer=0; a.peak=-1;a.lastHit=-1;a.applyTime=1.e6f;
 a.x={c[3],c[4],c[2]+.02f};a.dx=a.w=a.prevVel=a.prevAcc={};
 for(int i=0;i<12;i++)a.band[i]={};
 for(int i=0;i<8;i++)a.power[i]=0;
 a.force2=a.moment2=a.j2=0;
 for(int k=0;k<8;k++)a.costs[k]=0;
 EACH{
   a.z1[j]=a.z2[j]=0;if(j<3)a.loadpeak[j]=0;a.bias[j]=.35f*norm(r);a.q[j]=m[j+6];a.v[j]=a.ref[j]=a.rv[j]=a.cmd[j]=a.prev[j]=a.oldref[j]=a.older[j]=a.qa[j]=0;
 }a.rng=r;
}

D float coeff(float*c,V p){
 float a=clip(2+p.x*(2/.075f),0,3.99999f),b=clip(2+p.y*(2/.075f),0,3.99999f);
 int i=int(a),j=int(b);a-=i;b-=j;
 float*f=c+15+i*5+j;float u=a*a*(3-2*a),v=b*b*(3-2*b);
 return c[14]+.03f*mix(mix(f[0],f[1],v),mix(f[5],f[6],v),u);
}
// Credit one completed apex. Never integrate time above the target.
__host__ __device__ inline float height_score(float z){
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
// Local impact on a 150 mm square. No change to termination or action limits.
__host__ __device__ inline float edge_cost(float x,float y){
 float side=fmaxf(fabsf(x),fabsf(y));
 float u=fminf(1.f,fmaxf(0.f,(side-.035f)/.040f));
 return u*u*(3.f-2.f*u);
}
extern "C" float probe_edge(float x,float y){return edge_cost(x,y);}
__host__ __device__ inline float apex_reward(float z,float previous,int prior,int good){
 const bool pass=z>=.25f;
 const bool streak=pass && prior>0 && previous>=.25f;
 const bool finished=pass && prior==99 && good==99;
 return height_score(z)+(streak?2.f:0.f)+(finished?10.f:0.f);
}
extern "C" float probe_apex(float z,float previous,int prior,int good){
 return apex_reward(z,previous,prior,good);
}
__constant__ float corrections[2];
extern "C" int set_angles(float x,float y){float a[2]={x,y};return cudaMemcpyToSymbol(corrections,a,sizeof(a));}
D void flight(S&a,Pose f,float t,float&reward,float*heights){
 float*c=a.par;
 const float h=.002f; V g={0,0,-9.81f};
 if(t<c[1]){
    t=fminf(c[1],t+h);a.x={c[3]+.0015f*sinf(t*8+c[11]),c[4]+.0015f*sinf(t*11+c[12]),c[2]+.020f+.002f*sinf(t*13+c[13])};
    a.dx=get(c+5);a.w=get(c+8);return;
 }
 V old=a.x;
 V v=a.dx*(1-c[45]*h*a.dx.len());
 a.dx=v+g*h; a.x=old+(a.dx+v)*(.5f*h);
 if(a.x.z-f.p.z<.055f && t-a.lastHit>.075f){
   V p=f.B.local(a.x-f.p);float tx=fmaxf(0,fabsf(p.x)-.0712f);
   float lip=fmaxf(0,.0712f-fabsf(p.x));
   // Rounded sphere can touch the raised printed lip before the aluminium.
   float dz=sqrtf(fmaxf(0,.0004f-sq(lip)));
   float top=fmaxf(.020f,dz+.00266f);
   if(p.z<=top && p.z>.004f && tx<.0086f && fabsf(p.y)<.075f){
     float remain=clip((top-p.z)/fmaxf(.02f,-f.B.z.dot(v-f.v)),0,h);
     V ball=a.x-a.dx*remain;
     // Effective normal bias relative to measured grip, in world axes.
     // Include live +0.4/+0.8 deg correction once, as equivalent normal only.
     float comp=corrections[a.impacts>0];
     V n=(f.B.z+V{(comp-1.397074f)*.017453293f,-.426387f*.017453293f,0}).unit();V spot=ball-f.p+f.v*remain;
     V l=f.B.local(spot);
     V local=f.v+f.w.cross(spot);
     V rel=v+g*(h-remain)-local;
     if(rel.dot(n)<0){
       float speed=-rel.dot(n);
       float e=coeff(c,l)+C.contact[0]+C.contact[1]*sq(l.x/.075f)+C.contact[2]*sq(l.y/.075f)+C.contact[3]*(l.y/.075f)+C.contact[4]*(1/fmaxf(1,speed)-.45f);
       bool rim=top>.02001f;
       if(rim){
          float blend=clip((top-.020f)/.0012f,0,1);
          e=mix(e,.43f,blend);
          n=(n-f.B.x*copysignf(lip/.020f*.48f*blend,l.x)).unit();
       }
       V slip=rel+n.cross(a.w)*.020f;
       slip=slip-n*n.dot(slip);
       float normal=fmaxf(0,-(1+e)*rel.dot(n));
       V jt=slip*(-fminf(a.tangent,c[40]*normal/fmaxf(1.e-6f,slip.len())));
       a.w=a.w-n.cross(jt)*75.f-n*clip(n.dot(a.w),-3750*c[41]*normal,3750*c[41]*normal);
       a.w=a.w*a.spinCarry;
       V launch=local+rel+n*normal+jt;
       a.dx=launch+g*remain;a.x=ball+(launch+a.dx)*(.5f*remain);
       float delay=t+h-remain-a.lastHit;a.lastHit=t+h-remain;
       if(a.impacts<CAP+4){
         float *r=waveform+(blockDim.x*blockIdx.x+threadIdx.x)*STRIDE+100+10*a.impacts;
         r[0]=a.lastHit;r[1]=l.x;r[2]=l.y;r[3]=rim;r[4]=launch.x;r[5]=launch.y;r[6]=launch.z;r[7]=a.nb;r[8]=a.active;r[9]=local.z;
       }
       if(a.impacts++>0 && a.active && delay>.17f){
          a.hits++; a.peak=0;a.level=f.p.z+.02f;
          float d=hypotf(l.x,l.y);
          reward+=.65f*bell(d/.044f);
          reward-=edge_cost(l.x,l.y);
          float extent=fmaxf(fabsf(l.x),fabsf(l.y));
          a.outer+=extent>=.065f;a.radiusSum+=extent;a.edgeCount+=extent>=.050f;
          if(a.hits==1){a.firstEdge=extent>=.050f;a.firstRadius=extent;}
          if(a.hits<=10){a.firstTenEdge+=extent>=.050f;a.firstTenN++;}
          float z=launch.z;
          reward-=.36f*fminf(1,hypotf(launch.x,launch.y)/.35f);
          V landing=ball+launch*fmaxf(0,2*z/9.81f);
          reward+=.32f*bell(hypotf(landing.x,landing.y)/.065f);
          if(a.hits==1)a.firstV=f.v.z;
       }
     }
   }
 }
 if(a.peak>=0){
    a.peak=fmaxf(a.peak,a.x.z-a.level);
    if(a.dx.z<=0){
      float z=a.peak;
      reward+=apex_reward(z,a.previous,a.nb,a.good);
      if(a.nb==0)a.first=z;
      a.previous=z;
      if(a.nb<100)heights[a.nb]=z;
      a.nb++;a.sumH+=z;
      if(z>=.25f)a.good++;else a.all=0;
      a.peak=-1;
    }
 }
}
D float prod(const float*m,const float*x){float r=0;
 #pragma unroll
 EACH r+=m[j]*x[j];return r;
}
D V mat36(const float*m,const float*x){return {prod(m,x),prod(m+6,x),prod(m+12,x)};}
D V tcp(const float*m,const float*v){
 V r={};V p=get(m+72);
 #pragma unroll
 EACH r=r+get(m+30+3*j).cross(p-get(m+12+3*j))*v[j];
 return r;
}
D void servo(S&a,const float*m,float&reward,float*heights){
 float t=a.ct*.008f;
 if(t+.000001f>=a.applyTime){EACH a.cmd[j]=a.queue[j];a.applyTime=1.e6f;}
 float d=1.e-14f,scale=1.f,speed=1.e-10f,delta[6],u[6],qa[6],oldv[6],req[6];
 #pragma unroll
 EACH{delta[j]=a.cmd[j]-a.ref[j];d=fmaxf(d,fabsf(delta[j]));speed=fmaxf(speed,fabsf(a.rv[j]));}
 float ratio=fminf(fminf(.75f,powf(3.464101615f*d,2.f/3)),125*d)/d;
 #pragma unroll
 EACH{delta[j]=ratio*delta[j]-a.rv[j];scale=fmaxf(scale,fabsf(delta[j])/((j==3||j==4)?.072f:.048f));}
 #pragma unroll
 EACH u[j]=a.rv[j]+delta[j]/scale;
 V high=tcp(m,u);
 float mixv=1.f,br=fmaxf(0,1-.016f/speed);
 if(high.sq()>.09f){
   V low=tcp(m,a.rv)*br,b=high-low;
   float x=low.dot(b),y=b.sq();mixv=clip((sqrtf(fmaxf(0,x*x+y*(.09f-low.sq())))-x)/fmaxf(y,1.e-12f),0,1);
 }
 bool blocked=false;
 #pragma unroll
 EACH{
    u[j]=mix(a.rv[j]*br,u[j],mixv);float limit=j==2?3.14159265f:6.2831853f;
    if(fabsf(m[j]+a.ref[j]+u[j]*(.048f+fabsf(u[j])*.25f))>limit)blocked=true;
 }
 if(blocked){a.blocked++;reward-=.02f;}
 #pragma unroll
 EACH{
    oldv[j]=a.v[j];
    a.rv[j]=blocked?a.rv[j]*br:u[j];a.ref[j]+=.008f*a.rv[j];
 }
 float filtered[6];
 EACH{
 float x=a.ref[j],y=cfg[0]*x+a.z1[j];
 a.z1[j]=cfg[1]*x-cfg[3]*y+a.z2[j];
 a.z2[j]=cfg[2]*x-cfg[4]*y;
 filtered[j]=y;
 }
 float wn=a.par[42]-.223f*cfg[5],kd=2*wn*(a.par[43]+.389f*cfg[5])*cfg[7];
 Pose f=actual(fk(m,a.q,a.v,true),a);
 V p=f.p;
 #pragma unroll 1
 for(int k=0;k<4;k++){
    float age=1+fmaxf(0.f,a.par[44]-.382f*cfg[5])-.25f*k;
    #pragma unroll
    EACH{
      float ref=age<1?mix(filtered[j],a.oldref[j],age):mix(a.oldref[j],a.older[j],age-1);
      req[j]=cfg[6]*wn*wn*(ref-a.q[j]+m[6+j])-kd*a.v[j];
      a.v[j]+=req[j]*.002f;a.q[j]+=a.v[j]*.002f;
    }
    f.p=f.p+f.v*.002f;
    flight(a,f,t+.002f*k,reward,heights);
 }
 a.ct++;
 #pragma unroll
 EACH{a.older[j]=a.oldref[j];a.oldref[j]=filtered[j];qa[j]=125*(a.v[j]-oldv[j]);}
 if(!a.active)return;
 V v=actual(fk(m,a.q,a.v,true),a).v;
 V acc=(v-a.prevVel)*125.f,jerk=(acc-a.prevAcc)*125.f;
 a.prevVel=v;a.prevAcc=acc;
 // Linearized centroidal momentum and mass at this measured grip, including plate inertia.
 V force=mat36(m+111,qa),mom=mat36(m+129,qa)+mat36(m+111,a.q).cross({0,0,9.81f});
 float big=0,small=0,energy=0,brake=0,va=0,jcost=0;
 #pragma unroll
 for(int i=0;i<6;i++){
   const float*M=m+75+i*6;
   float tau=prod(M,req);
   if(i<3){
      big+=sq(tau);
      energy+=.5f*a.v[i]*(M[0]*a.v[0]+M[1]*a.v[1]+M[2]*a.v[2]);
      brake+=fmaxf(0,-a.v[i]*tau);
      va+=sq(qa[i]);jcost+=sq(125*(qa[i]-a.qa[i]));
   }else small+=sq(tau);
   a.qa[i]=qa[i];
 }
 float load=mom.sq()/144+force.sq()/225+acc.sq()/9+jerk.sq()/90000;
 reward-=.0015f*(fminf(25,load)+big/4+small+energy/.04f+brake/.20f+va/2+jcost/2500);
 // Spectral loss acts on simulated feedback, never on control signals.
 float *logp=waveform+(blockDim.x*blockIdx.x+threadIdx.x)*STRIDE;
 for(int k=0;k<2;k++){
    V vec=k?force:mom;
    if(vec.sq()>a.loadpeak[k]){
     float *r=logp+32*k;
     r[0]=a.ct*.008f;r[1]=a.samples*.008f;r[2]=a.hits;r[3]=a.impacts;r[4]=a.nb;r[5]=a.obs.cross-r[0];r[6]=r[0]-a.obs.stamp;
     r[7]=a.obs.dest.x;r[8]=a.obs.dest.y;r[9]=a.x.x;r[10]=a.x.y;r[11]=a.x.z;
     EACH{
       r[12+j]=qa[j];
       int o=k?111:129;
       V part=V{m[o+j],m[o+6+j],m[o+12+j]}*qa[j];
       if(!k)part=part+(V{m[111+j],m[117+j],m[123+j]}*a.q[j]).cross({0,0,9.81f});
       r[18+j]=part.dot(vec)/vec.len();r[24+j]=a.v[j];
     }
     r[30]=a.obs.hits;r[31]=vec.len();
    }
 }
 int phase=a.hits==0?0:(a.hits<5?1:(a.hits<100?2:3));
 logp[64+phase]=fmaxf(logp[64+phase],mom.len());
 logp[68+phase]=fmaxf(logp[68+phase],force.len());
 a.loadpeak[0]=fmaxf(a.loadpeak[0],mom.sq());a.loadpeak[1]=fmaxf(a.loadpeak[1],force.sq());a.loadpeak[2]=fmaxf(a.loadpeak[2],fabsf(qa[3]));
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
 a.samples++;a.moment2+=mom.sq();a.force2+=force.sq();a.j2+=jerk.sq();
 float costs[8]={load,big,small,energy,brake,va,jcost,acc.sq()};
 for(int i=0;i<8;i++)a.costs[i]+=costs[i];
}

// Camera exposures, calibrated projections and delayed triangulation.
D void capture(S&a,const float*m,float t,float end,V old){
  float*c=a.par;U&r=a.rng;
  History&h=a.obs;
  Rigid F=fk(m,a.q,a.v,false);
  float stamp[3],mean=0,ready=0;V O[3],dir[3];int count=0;
  for(int j=0;j<3;j++){
    float s=t+clip(c[73+j]+.001f*norm(r)*c[67+j],0,end-t);
    if(uni(r)<c[70+j])continue;
    ready=fmaxf(ready,s+.001f*(c[49+j]+2.4f*norm(r)));
    const float*u=C.cam[j];
    V o=j?get(u):F.point(get(m+60));
    Axes B=j?axes(u+3):F.R.mat(axes(m+63));
    V p=B.local(old+(a.x-old)*((s-t)/(end-t))-o);if(p.z<.025f)continue;
    float x=p.x/p.z,y=p.y/p.z,r2=x*x+y*y;
    float radial=1+r2*(u[16]+r2*(u[17]+r2*u[20]));
    float dx=x*radial+2*u[18]*x*y+u[19]*(r2+2*x*x),dy=y*radial+2*u[19]*x*y+u[18]*(r2+2*y*y);
    float d=.04f*u[12]/p.z,blur=a.dx.len()*c[j+46]*.001f*d/.04f;
    // White ball brightness proxy. Colour affects detection uncertainty only.
    float lum=c[64+j]*powf(.84f*(c[55+3*j]*.299f+c[56+3*j]*.587f+c[57+3*j]*.114f),c[52+j]);
    float gain=1+.8f*fabsf(lum-.84f);
    float ex=a.bias[2*j]+norm(r)*((j==0?.15f:j==1?.23f:.19f)+.045f*blur)*gain;
    float ey=a.bias[2*j+1]+norm(r)*((j?.28f:.33f)+.045f*blur)*gain;
    float X=dx*u[12]+u[14]+ex,Y=dy*u[13]+u[15]+ey;
    float half=d*.5f+1.5f,size=j?320:240;
    if(fminf(fminf(X,Y),size-fmaxf(X,Y))<half)continue;
    float tx=dx+ex/u[12],ty=dy+ey/u[13];
    x=tx;y=ty;
    for(int k=0;k<4;k++){
       float s2=x*x+y*y,k1=1+s2*(u[16]+s2*(u[17]+s2*u[20]));
       float xx=(tx-2*u[18]*x*y-u[19]*(s2+2*x*x))/k1;
       y=(ty-2*u[19]*x*y-u[18]*(s2+2*y*y))/k1;x=xx;
    }
    O[count]=o;dir[count]=B.apply({x,y,1}).unit();stamp[count]=s;mean+=s;count++;
  }
  if(count<2)return;
  mean/=count;
  float u=uni(r);
  float lag=u<.1f?mix(3,4.9329f,u*10):u<.5f?mix(4.9329f,8.6687f,(u-.1f)*2.5f):u<.9f?mix(8.6687f,15.1642f,(u-.5f)*2.5f):mix(15.1642f,22,(u-.9f)*10);
  V dv={};Sample last={},first={};int np=0;
  for(int j=1;j<=min(8,h.hits);j++){
     Sample y=h.past[(h.hits-j)&7];if(mean-y.t>=.085f)break;
     first=y;if(!np)last=y;np++;
  }
  if(np>1){
    float dt=last.t-first.t;dv=(last.p-first.p)*(1/fmaxf(dt,1.e-6f));
    if(dv.z<-.15f)dv.z-=9.81f*(mean-last.t+.5f*dt);
  }
  V row0={},row1={},row2={},rhs={};
  for(int i=0;i<count;i++){
    V l=dir[i];float ds=stamp[i]-mean;
    V p=O[i]-dv*ds;p.z+=4.905f*ds*ds;
    row0=row0+V{1,0,0}-l*l.x;row1=row1+V{0,1,0}-l*l.y;row2=row2+V{0,0,1}-l*l.z;
    rhs=rhs+p-l*l.dot(p);
  }
  V u0=row1.cross(row2),u1=row2.cross(row0),u2=row0.cross(row1);
  V p=(u0*rhs.x+u1*rhs.y+u2*rhs.z)*(1/fmaxf(1.e-6f,u0.dot(row0)));
  h.past[h.hits++&7]={p,mean};
  h.fifo[h.write++&15]={ready+lag*.001f,mean,p,1};
}
D void observe(S&a,float t){
 History&h=a.obs;
 while(h.read<h.write&&h.fifo[h.read&15].ready<=t){
   Packet b=h.fifo[h.read++&15];float dt=b.t-h.last.t,dz=b.p.z-h.last.p.z-.020f;
   V p=b.p;p.z-=.020f;
   if(dt<=0)continue;
   if(dt<.085f&&dz<-.012f&&dz/dt<-.45f)h.fall=1;
   if(h.fall&&dt>.007f&&dt<.066f&&dz>.010f&&dz/dt>.6f&&b.t-h.lastRise>.17f&&p.z>-.09f&&p.z<.19f){
      h.rising++;h.lastRise=b.t;h.fall=0;h.count=0;
      if(h.last.p.z<.11f)h.points[h.count++]=h.last;
   }
   h.last={p,b.t};
   if(!h.rising)continue;
   h.points[(h.count++)%10]=h.last;
   if(h.count<2)continue;
   int n=min(h.count,10);V sum={},sp={};float sd=0,ss=0;
   for(int j=0;j<n;j++){
     Sample pt=h.points[j];float d=pt.t-b.t;
     pt.p.z+=4.905f*d*d;sum=sum+pt.p;sp=sp+pt.p*d;sd+=d;ss+=d*d;
   }
   V v=(sp-sum*(sd/n))*(1/fmaxf(1.e-7f,ss-sd*sd/n));
   V z=(sum-v*sd)*(1.f/n);
   float incoming=sqrtf(fmaxf(0,v.z*v.z+19.62f*z.z)),eta=(v.z+incoming)/9.81f;
   if(incoming<.65f||eta<-.02f||eta>.75f)continue;
   h.p=z;h.v=v;h.cross=b.t+eta;h.dest=z+v*eta;h.dest.z=.02f;h.stamp=b.t;h.incoming=incoming;
   a.active=1;
 }
}
D void put(float*dst,V v){dst[0]=v.x;dst[1]=v.y;dst[2]=v.z;}
D void token(S&a,const float*m,float*mem,float*out){
 History&h=a.obs;
 float t=a.ct*.008f,age=t-h.stamp,eta=h.cross-t;
 Rigid b=fk(m,a.q,a.v,false),r=fk(m,a.ref,a.rv,false);
 V p=b.shift,v=b.c,pr=r.shift,vr=r.c;
 Axes B={b.R.x*(-1),b.R.y*(-1),b.R.z};
 float*tok=mem+36*(a.steps%36);
 bool tracked=eta>.07f&&age<.35f&&hypotf(h.v.x,h.v.y)<.65f;
 if(tracked){
    float z=age+.07f;
    V x=h.p+h.v*z;x.z+=.02f-4.905f*z*z;
    V w=h.v;w.z-=9.81f*z;
    put(tok,B.local(x-p)*4);put(tok+3,B.local(w-v)*(1.f/3));
    put(tok+6,B.local(h.dest-p)*8);tok[9]=eta*2;tok[10]=age*5;tok[11]=1;
 }else for(int j=0;j<12;j++)tok[j]=0;
 put(tok+12,B.local(p)*(-8));put(tok+15,{B.x.z,B.y.z,B.z.z});
 put(tok+18,B.local(v)*4);put(tok+21,B.local(pr-p)*20);put(tok+24,B.local(vr)*4);
 float period=clip(2*clip(h.incoming,1.2f,3.45f)/9.81f,.30f,.68f);
 float phi=(.115f-eta)*6.283185307f/period;
 tok[27]=out[306]=sinf(phi);tok[28]=out[307]=cosf(phi);tok[29]=period*2;
 EACH{tok[30+j]=a.prev[j];out[288+j]=a.q[j]*10;out[294+j]=a.v[j]*3;out[300+j]=(a.ref[j]-a.q[j])*20;}
 int lags[8]={0,2,5,9,14,20,27,35};
 for(int k=0;k<8;k++){
   int idx=a.steps-lags[k];
   for(int j=0;j<36;j++)out[k*36+j]=idx<0?0:mem[(idx%36)*36+j];
 }
 out[308]=clip(h.dest.x/.065f,-3,3);out[309]=clip(h.dest.y/.065f,-3,3);
 out[310]=clip(h.v.x/.25f,-3,3);out[311]=clip(h.v.y/.25f,-3,3);
 out[312]=clip((h.incoming-2.4f)/.6f,-3,3);out[313]=clip(age/.25f,-3,3);
}

__global__ void step(int n,S*states,const float*table,const float*cases,const float*actions,float*stats,float*heights,float*transition,int seed,int validation){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return; S&a=states[i];
 float*h=heights+i*100,*row=stats+i*37,*out=transition+i*4;
 if(seed){
    a.rng=(i+1)*747796405u+U(seed)*2891336453u;a.rng^=a.rng>>16;a.rng=a.rng*2246822519u+1u;
    init(a,table,cases?cases+i*76:nullptr);
    return;
 }
 out[0]=out[1]=out[2]=out[3]=0;
 if(a.started<0)return;
 const float*m=table+159*int(a.par[0]);float rew=0;
 float t=a.ct*.008f;V old=a.x;
 out[0]=a.active;out[1]=a.steps==0;
 if(a.active){
   if(a.steps++==0)a.water=1000*(t-a.lastHit);
   EACH{
      float w=actions[6*i+j],limit=j==2?3.14159265f:6.28318531f;
      rew-=.001f*sq(w-a.prev[j])+.00035f*sq(w);
      a.prev[j]=w;a.queue[j]=clip(w+m[j],-limit,limit)-m[j];
   }
   a.applyTime=t+C.lag[min(999,int(uni(a.rng)*1000))]*.001f;
 }
 a.tick++;int nt=(a.tick*125+59)/60;
 while(a.ct<nt)servo(a,m,rew,h);
 float end=a.ct*.008f;
 capture(a,m,t,end,old);
 if(a.active)a.ret+=rew;
 out[2]=a.active?rew:0;
 if(a.nb>=(i<1000?CAP:100)||a.steps>=480*CAP||a.x.z<actual(fk(m,a.q,a.v,true),a).p.z-.078f||end>a.par[1]+CAP*1.f+1.f){
    out[3]=1;
    float *rec=waveform+i*STRIDE;
    Pose lf=actual(fk(m,a.q,a.v,true),a);
    V miss=lf.B.local(a.x-lf.p);
    rec[83]=miss.x;rec[84]=miss.y;
    rec[72]=end;rec[73]=a.x.z<actual(fk(m,a.q,a.v,true),a).p.z-.078f;
    rec[74]=a.par[2];rec[75]=a.par[3];rec[76]=a.par[4];rec[77]=a.par[5];rec[78]=a.par[6];
    rec[79]=a.obs.hits;rec[80]=a.obs.stamp;rec[81]=a.x.x;rec[82]=a.x.y;
    row[0]=1;row[1]=a.nb;row[2]=a.good;row[3]=a.nb>=100&&a.all;row[4]=a.first;
    row[5]=a.firstV;row[6]=a.ret;row[7]=a.steps;row[8]=a.active;
    row[34]=sqrtf(a.loadpeak[0]);row[35]=sqrtf(a.loadpeak[1]);row[36]=a.loadpeak[2];row[9]=a.water;float k=1.f/max(1,a.samples);
    row[10]=sqrtf(a.moment2*k);row[11]=sqrtf(a.force2*k);row[12]=sqrtf(a.j2*k);
    row[13]=a.blocked;row[14]=a.impacts;row[15]=a.par[0];
    for(int l=0;l<8;l++)row[16+l]=a.costs[l]*k;
    row[16]=a.hits;row[17]=a.radiusSum;row[18]=a.edgeCount;row[19]=a.firstEdge;row[20]=a.firstRadius;row[21]=a.firstTenEdge;row[22]=a.firstTenN;row[23]=a.outer;row[24]=a.par[14];row[25]=a.par[1];for(int c=0;c<8;c++)row[26+c]=sqrtf(a.power[c]*k);
    if(validation)a.started=-1;else init(a,table,nullptr);
 }else observe(a,end);
}
__global__ void pack(int n,S*s,const float*mounts,float*mem,float*x,float*start){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
 S&a=s[i];x+=i*314;
 start[i]=a.steps==0;
 if(a.active&&a.started>=0)token(a,mounts+159*int(a.par[0]),mem+i*1296,x);
 else for(int j=0;j<314;j++)x[j]=0;
}
extern "C" int bytes(){return sizeof(S);}
extern "C" int config(float*t){return cudaMemcpyToSymbol(C,t,sizeof(Tables));}
extern "C" int advance(cudaStream_t stream,int n,S*s,float*mounts,float*cases,float*act,float*stats,float*heights,float*tr,float*mem,float*x,float*start,int seed,int validation){
 step<<<(n+127)/128,128,0,stream>>>(n,s,mounts,cases,act,stats,heights,tr,seed,validation);
 pack<<<(n+127)/128,128,0,stream>>>(n,s,mounts,mem,x,start);
 return cudaGetLastError();
}

