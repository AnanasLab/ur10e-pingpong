from pathlib import Path
p=Path('sim.cu')
s=p.read_text()
code=Path('../notch/patch.py').read_text()
exec(code[code.index("s=p.read_text()"):code.index("s=s.replace(' float bands")])
s=s.replace('if(j<3)a.loadpeak[j]=0;','').replace(',loadpeak[3]','')
s=s[:s.index(' // Linear interpolation')]+''' // 0 to 3, smoothly saturated at 30 cm
 float u=fminf(1.f,fmaxf(0.f,(z-.10f)/.20f));
 return 3.f*u*u*(3.f-2.f*u);
}
'''+s[s.index('// Local impact'):]
s=s.replace('1.25f*u*u','2.f*u*u').replace('1.5f*v*v','2.f*v*v')
s=s[:s.index(' const bool pass=z')]+''' return 3.f+height_score(z);
}
'''+s[s.index('extern "C" float probe_apex'):]
s=s.replace('+=.65f*bell','+=2.f*bell').replace('-=.36f*fminf','-=.75f*fminf').replace('+=.32f*bell','+=1.f*bell')
s=s.replace('reward-=.012f*vib;', '''reward-=.036f*vib;
 reward-=.0015f*(sq(mom.sq()/144.f)+sq(force.sq()/225.f));''')
s=s.replace('(!validation && i<n/2)?5:100','validation?100:(i<n/4?5:(i<3*n/4?100:500))').replace('a.steps>=4800','a.steps>=(cap==500?24000:4800)').replace('end>a.par[1]+81.0f','end>a.par[1]+(cap==500?401.f:81.f)').replace('5/100 cap','5/100/500 cap')
p.write_text(s)
p=Path('cudaenv.py')
s=p.read_text().replace('    return lib,fit','''    b=1/(1+np.tan(np.pi/125))
    a=-2*b*np.cos(2*np.pi*6.15/125)
    c=np.array([b,a,b,a,2*b-1,10/45,1,1,0],dtype='f')
    assert lib.set_cfg(ct.c_void_p(c.ctypes.data))==0
    return lib,fit''')
p.write_text(s)
p=Path('train_cuda.py')
s=p.read_text().replace('beta=.10','beta=float(Path("beta").read_text())').replace("vibration_v7","notch_v8").replace('train_caps=[5,100]','train_caps=[5,100,100,500]').replace("json.load(open('selected.json'))['source']","'v7 final 6c4c141a7379'").replace('rows[:N//2,1]','rows[:N//4,1]').replace('rows[N//2:,1]','rows[3*N//4:,1]').replace('+.25*critic+beta*reg','+.25*critic+beta*reg')
p.write_text(s)
p=Path("probe4.py")
s=p.read_text().replace('N//2','N//4')
p.write_text(s)
