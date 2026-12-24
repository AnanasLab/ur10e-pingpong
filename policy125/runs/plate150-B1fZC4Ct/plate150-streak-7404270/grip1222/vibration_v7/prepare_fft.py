from pathlib import Path
src=Path('measure.cu').read_text().replace('#include "band.h"', '''#include "band.h"
__device__ float* waveform;
extern "C" int set_wave(float*x){return cudaMemcpyToSymbol(waveform,&x,sizeof(x));}''')
src=src.replace(' a.samples++;',''' if(a.samples<1125){
 int id=blockDim.x*blockIdx.x+threadIdx.x;
 float* wr=waveform+(1125*id+a.samples)*6;
 wr[0]=qa[3];wr[1]=prod(m+81,qa);wr[2]=mom.x;wr[3]=mom.y;wr[4]=mom.z;wr[5]=acc.z;
 }
 a.samples++;''')
Path('fft.cu').write_text(src)
Path('fft_env.py').write_text(Path('measure_env.py').read_text().replace('./measure.so','./fft.so'))
src=Path('measure.py').read_text().replace('measure_env','fft_env').replace('w=World',"""wave=t.empty((n,1125,6),device='cuda')
assert lib.set_wave(ct.c_void_p(wave.data_ptr()))==0
w=World""")
Path('fft_trace.py').write_text(src.split('        for i in range(250)')[0]+'''        wave.fill_(float("nan"))
        for i in range(35):g.replay()
        np.save(name+'-wave.npy',wave.cpu().numpy())
        print(name, t.isfinite(wave[:,-1,0]).sum().item())
run()
''')
