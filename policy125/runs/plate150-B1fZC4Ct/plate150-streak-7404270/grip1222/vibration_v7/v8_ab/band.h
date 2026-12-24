// 125 Hz, butter(2, [5,8], fs=125, btype="bandpass", output="sos").
// Two DF-II transposed sections. Zero state on physical reset only.
struct Band {
 float u,v,w,z;
 __host__ __device__ float step(float x) {
   float b=.00512927f*x;
   float h=b+u;
   u=2*b+1.75132690f*h+v;
   v=b-.88343019f*h;
   float y=h+w;
   w=-2*h+1.84596428f*y+z;
   z=h-.91455963f*y;
   return y;
 }
};
extern "C" void probe_filter(float*x,int n){Band a={};for(int i=0;i<n;++i)x[i]=a.step(x[i]);}
