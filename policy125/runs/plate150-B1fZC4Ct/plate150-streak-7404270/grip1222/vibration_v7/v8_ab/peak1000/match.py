from pathlib import Path
s=Path('fft.cu').read_text().replace('a.nb>=CAP||','a.nb>=(i<1000?CAP:100)||')
s=s.replace('    rec[72]=end;', '''    Pose lf=actual(fk(m,a.q,a.v,true),a);
    V miss=lf.B.local(a.x-lf.p);
    rec[83]=miss.x;rec[84]=miss.y;
    rec[72]=end;''')
Path('same.cu').write_text(s)
p=Path('test.py').read_text().replace('else 1000','else 8192').replace('x=x,w=wave.cpu().numpy()', 'x=x[:1000],w=wave[:1000].cpu().numpy()').replace("'run%d.npz'","'same%d.npz'")
Path('same.py').write_text(p)
