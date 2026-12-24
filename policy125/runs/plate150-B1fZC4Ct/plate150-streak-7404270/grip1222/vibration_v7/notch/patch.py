from pathlib import Path
p=Path('fft.cu')
s=p.read_text().replace(' Band band[12];',' float z1[6],z2[6],loadpeak[3]; Band band[12];').replace('__constant__ Tables C;', '''__constant__ Tables C;
__constant__ float cfg[9];
extern "C" int set_cfg(float*p){return cudaMemcpyToSymbol(cfg,p,9*sizeof(float));}''')
s=s.replace('a.bias[j]=.35f','a.z1[j]=a.z2[j]=0;if(j<3)a.loadpeak[j]=0;a.bias[j]=.35f')
s=s.replace('const float wn=a.par[42],kd=2*wn*a.par[43];','''float filtered[6];
 EACH{
 float x=a.ref[j],y=cfg[0]*x+a.z1[j];
 a.z1[j]=cfg[1]*x-cfg[3]*y+a.z2[j];
 a.z2[j]=cfg[2]*x-cfg[4]*y;
 filtered[j]=y;
 }
 float wn=a.par[42]-.223f*cfg[5],kd=2*wn*(a.par[43]+.389f*cfg[5])*cfg[7];''').replace('1+a.par[44]','1+fmaxf(0.f,a.par[44]-.382f*cfg[5])').replace('mix(a.ref[j],a.oldref','mix(filtered[j],a.oldref').replace('a.oldref[j]=a.ref[j]','a.oldref[j]=filtered[j]').replace('req[j]=wn*wn*','req[j]=cfg[6]*wn*wn*')
s=s.replace(' float bands[8]={};',''' a.loadpeak[0]=fmaxf(a.loadpeak[0],mom.sq());a.loadpeak[1]=fmaxf(a.loadpeak[1],force.sq());a.loadpeak[2]=fmaxf(a.loadpeak[2],fabsf(qa[3]));
 float bands[8]={};''').replace('stats+i*34','stats+i*37').replace('row[9]=a.water','row[34]=sqrtf(a.loadpeak[0]);row[35]=sqrtf(a.loadpeak[1]);row[36]=a.loadpeak[2];row[9]=a.water')
assert 'float z1' in s and 'a.z1[j]=a.z2' in s
p.write_text(s)
p=Path('fft_env.py');p.write_text(p.read_text().replace('alloc(34)','alloc(37)'))
src=Path('fft_trace.py').read_text().split('    ref=np.load')[0].replace('start.npz','final.npz')
Path('sweep.py').write_text(src+'''    import itertools
    ref=np.load("final-case0.4_0.8.npy")
    assert lib.set_angles(ct.c_float(.4),ct.c_float(.8))==0
    window=t.hann_window(1000,device='cuda',periodic=False)[None,:,None]
    for alt in [0,1]:
     for ms,gain in itertools.product([80,90,100,120],[100,80,60]):
      if alt and gain==100:continue
      for freq,width in [(0,0),(6.15,1),(6.15,2),(6.5,3),(7.65,1)]:
        tag=f"{alt}_{ms}_{gain}_{freq}_{width}"
        if Path(tag+".npy").exists():continue
        st=time.time()
        b=1/(1+np.tan(np.pi*width/125))
        a=-2*b*np.cos(2*np.pi*freq/125)
        r=gain/100
        c=np.array([b,a,b,a,2*b-1,(ms-80)/45,r,np.sqrt(r) if alt else r,0],dtype='f')
        if not freq:c[:5]=[1,0,0,0,0]
        assert lib.set_cfg(ct.c_void_p(c.ctypes.data))==0
        wave.fill_(float("nan"))
        w.reset(8513147);w.first.zero_();w.mem.zero_()
        for i in range(250):g.replay()
        x=w.stats.cpu().numpy()
        assert (x[:,0]==1).all() and np.array_equal(x[:,[15,24,25]],ref[:,[15,24,25]]) and np.isfinite(x).all()
        y=wave[:,125:]
        p=t.fft.rfft((y-y.mean(1,keepdim=True))*window,dim=1).abs().square()*(2/(1000*window.square().sum()))
        cols=[]
        for lo,hi in [(40,64),(44,52),(58,64),(65,120),(12,21)]:
            z=p[:,lo:hi+1].sum(1)
            cols.extend([z[:,0],z[:,1],z[:,2:5].sum(1),z[:,5]])
        out=np.column_stack((x,t.stack(cols,1).sqrt().cpu().numpy()))
        np.save(tag+'.npy',out)
        if tag=="0_80_100_0_0":print("baseline mismatch",sum(x[:,1]!=ref[:,1]))
        print(tag,round(time.time()-st,1),x[:,1].mean(),sum(x[:,1]==100),np.nanmedian(out[:,39]),flush=True)
run()
''')
