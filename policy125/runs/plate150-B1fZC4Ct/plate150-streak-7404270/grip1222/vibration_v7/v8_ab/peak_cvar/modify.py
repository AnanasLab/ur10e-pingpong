from pathlib import Path
p=Path('sim.cu')
s=p.read_text().replace('struct S {','''__constant__ float eta95;
extern "C" int set_eta(float x){return cudaMemcpyToSymbol(eta95,&x,sizeof(float));}
struct S {
 float jmax,eta;
''').replace('a.outside65=0;','a.outside65=0;a.jmax=0;a.eta=eta95;')
s=s.replace('float tauJ2=prod(m+81,qa); reward-=.004f*sq(sq(tauJ2/6.f));','''float prevMax=a.jmax;
 a.jmax=fmaxf(prevMax,fabsf(prod(m+81,qa)));
 reward-=.035f*(sq(a.jmax)-sq(prevMax))+10.f*(fmaxf(0,a.jmax-a.eta)-fmaxf(0,prevMax-a.eta));''')
s=s.replace('stats+i*34','stats+i*35').replace('row[0]=1;', 'row[34]=a.jmax;row[0]=1;')
p.write_text(s)
p=Path('cudaenv.py');p.write_text(p.read_text().replace('alloc(34)','alloc(35)').replace('    return lib,fit','    assert lib.set_eta(ct.c_float(16.))==0\n    return lib,fit'))
p=Path('train_cuda.py')
s=p.read_text().replace('notch_j2_v9','peak_cvar').replace('step=0;total=0','eta=16.;step=0;total=0').replace('    diag=update(warm)','''    if step%5==0:
        rows=world.stats.cpu().numpy()
        peaks=rows[(rows[:,0]>0)&(rows[:,8]>0),34]
        if len(peaks)>100:
            eta=.9*eta+.1*float(np.percentile(peaks,95))
            assert lib.set_eta(ct.c_float(eta))==0
    diag=update(warm)''').replace('    score=result[\'mean\']-', '''    result.update(p95=float(np.percentile(a[:,34],95)),cvar95=float(np.sort(a[:,34])[-20:].mean()),eta=eta)
    score=result['mean']-1.5*result['cvar95']-''')
p.write_text(s)
