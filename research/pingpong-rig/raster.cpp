#include <algorithm>
#include <cmath>
using namespace std;
struct V{
 double x,y,z;
 V operator-(V a){return {x-a.x,y-a.y,z-a.z};}
 V cross(V a){return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
 double dot(V a){return x*a.x+y*a.y+z*a.z;}
};
extern "C" void raster(int n,V*mesh,V*ray,double*depth,int*id){
 for(int j=0;j<n;j++){
    V A=mesh[3*j],B=mesh[3*j+1],C=mesh[3*j+2];
    if(max({A.z,B.z,C.z})<.005)continue;
    double l=1,r=-1,t=1,b=-1;
    for(auto p:{A,B,C}){
        if(p.z<.001){l=t=-2;r=b=2;break;}
        l=min(l,p.x/p.z);r=max(r,p.x/p.z);t=min(t,p.y/p.z);b=max(b,p.y/p.z);
    }
    // Conservative bound includes lens distortion
    int x0=max(0,int(211+217*l)-10),x1=min(424,int(213+217*r)+10);
    int y0=max(0,int(120+217*t)-8),y1=min(240,int(122+217*b)+8);
    V E=B-A,F=C-A,N=E.cross(F);double D=N.dot(A);
    V G=F.cross(A),H=A.cross(E);
    for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
        int i=y*424+x;V q=ray[i];
        double u=N.dot(q);
        if(abs(u)<1e-16) continue;
        double z=D/u;if(z<=.003||z>=depth[i])continue;
        double a=G.dot(q)/u,b=H.dot(q)/u;
        if(a<0||b<0||a+b>1)continue;
        depth[i]=z;id[i]=j;
    }
 }
}
