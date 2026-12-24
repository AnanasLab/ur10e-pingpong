// Offline only. SI units. No robot interface.
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
struct Vec {
    double x=0,y=0,z=0;
    Vec operator*(double s)const{return {x*s,y*s,z*s};}
    Vec operator+(Vec r)const{return {x+r.x,y+r.y,z+r.z};}
    Vec operator-(Vec r)const{return {x-r.x,y-r.y,z-r.z};}
    double dot(Vec r)const{return x*r.x+y*r.y+z*r.z;}
    Vec cross(Vec r)const{return {y*r.z-z*r.y,z*r.x-x*r.z,x*r.y-y*r.x};}
    double norm()const{return sqrt(dot(*this));}
    Vec limit(double m)const{return *this*min(1.,m/max(norm(),1.e-12));}
};
#include "camera.h"
struct Rand {
    uint64_t s;
    double u(){s^=s>>12;s^=s<<25;s^=s>>27;return ((s*2685821657736338717ULL)>>11)*0x1p-53;}
    double w(){return 2*u()-1.;}
    double n(){return (u()+u()+u()+u()+u()+u()-3.)*1.41421356237;}
    Vec disk(double r){double a=u()*6.28318530718,t=r*sqrt(u());return {t*cos(a),t*sin(a)};}
};
struct Sample {double t;Vec p;};
struct Stroke {double z,v,a;};
struct Motor {
    double omega,phase,A,rounding;
    // Integrate an acceleration plateau with linear reversals of length 2s.
    Stroke rounded(double t){
        double i=(omega*t+phase)/3.141592653589793;
        int k=int(floor(i+.5));
        double h=1.5707963267948966/omega,x=2*h*(i-k),u=abs(x),s=h*rounding;
        double a=(k%2==0?1:-1)*A;
        double z=u<s?(h-s/2-u*u/(6*s))*u:h*u-.5*u*u-s*s/6;
        return {a*copysign(z,x),a*(u<s?h-s/2-u*u/(2*s):h-u),-a*clamp(x/s,-1.,1.)};
    }
    Stroke eval(double t){
        if(rounding>0)return rounded(t);
        double w=omega*t+phase,s=sin(w),c=cos(w),s2=s*s,c2=c*c;
        double s3=s*(3-4*s2),s5=s*(5+s2*(-20+16*s2)),c3=c*(4*c2-3),c5=c*(5+c2*(-20+16*c2));
        return {A*(s+.03*s3+.0044*s5),A*omega*(c+.09*c3+.022*c5),-A*omega*omega*(s+.27*s3+.11*s5)};
    }
};
// Maximum fraction of requested tilt acceleration within the joint budgets.
// Coefficients from the inverse Jacobian at the selected neutral pose.
double gain(Vec a,double z){
    double g=1;
    auto bound=[&](double b,double v){
        if(abs(v+b)>2.835)g=min(g,(copysign(2.835,v)-b)/v);
    };
    bound(1.795105*z,-.003201*a.x-1.930949*a.y);
    bound(-1.007298*z,.001801*a.x+.697636*a.y);
    bound(-.78815*z,.001335*a.x+.19664*a.y);
    bound(.001167*z,-.99998*a.x+.2735*a.y);
    return max(0.,g);
}
void episode(const double *p,const double *c,int seed,int goal,double *out,double *trace,int nmax){
    Rand r{uint64_t(seed)+132142213};r.u();r.u();
    Rand side_rng{uint64_t(seed)+31233662};side_rng.u();side_rng.u();
    Rand cam{uint64_t(seed)+55999032};cam.u();cam.u();
    const double e0=c[0]+(c[1]-c[0])*r.u(),delay=c[2]+c[3]*r.w(),dt=c[14];
    const double drag=.13*(1+.12*r.w()),fr=.32+.08*r.w();
    const double T=p[0],w=6.28318530718/T;
    double h=9.81*T*T/8+c[8]*r.w();
    Motor motor{w,p[2]-3.14159265359+w*c[9]*r.w(),p[8]>0?p[1]:p[1]/(.84460*w*w),p[8]};
    Vec b=r.disk(c[6]),v=r.disk(c[7]),spin=r.disk(c[10]);
    b.z=h+.020;
    Vec tilt{},vel{},target{};
    Sample samples[128]{};int head=0,read=0;
    double next=cam.u()/c[4],t=0,peak=0,rad=0,sq=0,tsq=0,peakSum=0,last=0;
    int hits=0,why=0,n=0;double maxTilt=0,maxSpeed=0,maxVz=0;
    const Vec up{0,0,1};
    Stroke S=motor.eval(0);
    for(int it=0;t<(goal+3)*.51;++it){
        if(trace && n<nmax){
            double *a=trace+10*n++;
            a[0]=t;a[1]=b.x;a[2]=b.y;a[3]=b.z;a[4]=S.z;a[5]=tilt.x;a[6]=tilt.y;a[7]=hits;a[8]=S.v;a[9]=v.z;
        }
        if(hits>=goal)break;
        if(t+1e-10>=next){
            next+=1/c[4];
            auto obs=measure(b,tilt,S.z);
            if(cam.u()>=c[12] && !obs.clip && obs.visible>=60 && (!side.sigma || triangulate(b,tilt,S.z,obs.pos,side_rng.n(),side_rng.n())))
                samples[head++%128]={t,{obs.pos.x+c[5]*cam.n(),obs.pos.y+c[5]*cam.n()}};
        }
        if(read<head && samples[read%128].t+delay<=t+1.e-10){
            Sample m=samples[read++%128];
            double st=0,stt=0,count=0;
            Vec sp{},stp{};
            for(int j=read-1;j>=0&&j>=read-40;j--){
                Sample z=samples[j%128];double a=z.t-m.t;
                if(a < -p[7])break;
                st+=a;stt+=a*a;count+=1;sp=sp+z.p;stp=stp+z.p*a;
            }
            Vec slope=(stp*count-sp*st)*(1./max(1e-8,count*stt-st*st));
            Vec pos=(sp-slope*st)*(1/count);
            target=(pos*(-p[3])+slope*(-p[4])).limit(.065);
        }
        Stroke E=motor.eval(t+dt);
        Vec a=((target-tilt)*(p[5]*p[5])-vel*(2*p[6]*p[5])).limit(2.3);
        a=a*gain(a,(E.v-S.v)/dt);
        Vec prevtilt=tilt;tilt=tilt+vel*dt+a*(.5*dt*dt);vel=vel+a*dt;
        maxTilt=max(maxTilt,tilt.norm());maxSpeed=max(maxSpeed,vel.norm());maxVz=max(maxVz,abs(S.v));
        // Quadratic drag. Split the step at crossing of the moving plane.
        Vec acc=up*(-9.81)-v*(drag*v.norm());
        Vec end=b+(v+acc*(dt*.5))*dt;
        Vec n0=up+prevtilt,n1=up+tilt;
        double d0=b.dot(n0)-S.z-.02*n0.norm(),d1=end.dot(n1)-E.z-.02*n1.norm();
        peak=max(peak,b.z-.020);
        if(d1<=0&&d0>0){
            double f=clamp(d0/(d0-d1),0.,1.),u=f*dt;
            b=b+(v+acc*(u*.5))*u;v=v+acc*u;
            Vec nn=n0+(n1-n0)*f;nn=nn*(1./nn.norm());
            Vec touch=b-nn*.02;
            double radius=hypot(touch.x,touch.y);
            if(radius>.073){why=1;break;}
            if(peak<.060 || (hits>0 && t+u-last<.15)){why=2;break;}
            double vn=S.v+f*(E.v-S.v)-vel.dot(touch);
            Vec rel=v-up*vn;
            double speed=rel.dot(nn);
            if(speed>-.1){why=2;break;}
            double e=clamp(e0+c[11]*r.n(),.5,.995);
            Vec normal=nn*(-(1+e)*speed);
            // spin stores radius times angular velocity. Thin spherical shell I=2mr²/3.
            Vec slip=rel-nn*speed-spin.cross(nn);
            Vec jt=(slip*(-fr)).limit(.32*normal.norm());
            spin=spin-nn.cross(jt)*1.5;
            v=v+normal+jt+Vec{c[13]*r.n(),c[13]*r.n(),0.};
            double rem=dt-u;acc=up*(-9.81)-v*(drag*v.norm());
            b=b+(v+acc*(.5*rem))*rem;v=v+acc*rem;
            ++hits;last=t+u;rad=max(rad,radius);sq+=radius*radius;peakSum+=peak;peak=0;
        }else{b=end;v=v+acc*dt;}
        tsq+=dt*tilt.dot(tilt);
        if(t-last>.50 || b.z<0){why=3;break;}
        S=E;t=(it+1)*dt;
    }
    out[0]=hits;out[1]=why;out[2]=rad;out[3]=sqrt(sq/max(1,hits));out[4]=peakSum/max(1,hits);
    out[5]=maxTilt;out[6]=maxSpeed;out[7]=maxVz;out[8]=e0;out[9]=t;out[10]=n;out[11]=tsq;
}
extern "C" void run(const double*p,const double*c,int first,int num,int goal,double *out,double*trace,int nmax){
    for(int j=0;j<num;j++)episode(p,c,first+j,goal,out+j*12,trace,nmax);
}
