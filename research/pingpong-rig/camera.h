// Calibrated 424x240 ray table, rigid hand and paddle z buffer.
// Measurement input is the visible binary silhouette, without an RGB classifier.
struct Camera{
    Vec O,axis[3]; const Vec* ray; const double *area,*depth;
};
Camera eye;
double bias;
extern "C" void optics(const Vec*o,const Vec*axes,const Vec*r,const double*area,const double*z,double offset){
    eye={*o,{axes[0],axes[1],axes[2]},r,area,z};bias=offset;
}
Vec rotate(Vec b,Vec t){
    double f=1./sqrt(1+t.dot(t));Vec k={-f*t.y,f*t.x,0};
    Vec v=k.cross(b);return b+v+k.cross(v)*(1./(1+f));
}
struct Observation{Vec pos;int total,visible;bool clip;};
Observation measure(Vec ball,Vec tilt,double paddleZ){
    Vec c=rotate(ball-Vec{0,0,paddleZ},tilt*(-1))-eye.O;
    double zz=c.dot(eye.axis[2]),x=c.dot(eye.axis[0])/zz,y=c.dot(eye.axis[1])/zz;
    double f=217.,rx=211.946+f*x,ry=120.393+f*y;
    if(zz<=.02 || rx<-50 || rx>479 || ry<-45 || ry>280)return {{},0,0,true};
    int ext=int(6+1.35*f*.02/zz);
    int xa=max(0,int(rx)-ext),xb=min(424,int(rx)+ext+1),ya=max(0,int(ry)-ext),yb=min(240,int(ry)+ext+1);
    int total=0,visible=0;bool clip=false;
    double d2=c.dot(c)-.0004,omega=0;Vec a{};
    for(int j=ya;j<yb;++j)for(int i=xa;i<xb;++i){
        int n=424*j+i;Vec v=eye.ray[n];double proj=v.dot(c);
        if(proj*proj<d2 || proj<0) continue;
        total++;if(j==0||j==239||i==0||i==423)clip=true;
        if(proj-sqrt(proj*proj-d2)>eye.depth[n])continue;
        visible++;double w=eye.area[n];omega+=w;a=a+v*w;
    }
    if(visible<60)return {{},total,visible,clip};
    double h=omega/(2*3.141592653589793);
    // Invert the measured solid angle of a known 20 mm radius sphere.
    // bias is an optional systematic diameter error in pixels.
    double range=.020/(sqrt(h*(2.-h))+bias/(2*f));
    Vec rel=eye.O+a*(range/a.norm());
    Vec pos=rotate(rel,tilt);pos.z+=paddleZ;
    return {pos,total,visible,clip};
}
extern "C" void inspect_frames(int n,const double *t,double*result){
    for(int i=0;i<n;i++,t+=10,result+=6){
        auto a=measure({t[1],t[2],t[3]},{t[5],t[6],0},t[4]);
        result[0]=a.pos.x;result[1]=a.pos.y;result[2]=a.pos.z;result[3]=a.total;result[4]=a.visible;result[5]=a.clip;
    }
}
struct SideCamera{Vec O,axis[3];double sigma;};
SideCamera side;
extern "C" void set_side(const Vec*o,const Vec*axes,double sigma){
    side={*o,{axes[0],axes[1],axes[2]},sigma};
}
Vec unit(Vec a){return a*(1./a.norm());}
bool triangulate(Vec b,Vec tilt,double z,Vec& obs,double dx,double dy){
    // Matched capture times. Center observations on rectified 640x480 D455.
    Vec a=b-side.O;
    double depth=a.dot(side.axis[2]);
    double u=(a.dot(side.axis[0])/depth+dx*side.sigma/387.);
    double v=(a.dot(side.axis[1])/depth+dy*side.sigma/387.);
    if(abs(u*387)>300 || v*387+250+387*.021/depth>=480)return false;
    Vec ray=unit(side.axis[2]+side.axis[0]*u+side.axis[1]*v);
    Vec origin=rotate(eye.O,tilt)+Vec{0,0,z},wrist=unit(obs-origin);
    Vec delta=side.O-origin;
    double co=ray.dot(wrist);
    double t=(delta.dot(wrist)-co*delta.dot(ray))/(1-co*co);
    double s=co*t-delta.dot(ray);
    obs=(origin+wrist*t+side.O+ray*s)*.5;
    return true;
}
