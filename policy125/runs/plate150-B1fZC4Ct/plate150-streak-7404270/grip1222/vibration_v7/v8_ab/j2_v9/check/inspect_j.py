from pathlib import Path
s=Path('../sim.cu').read_text().replace(' float activeX;', ' float diag[14];float activeX;').replace('a.outside65=0;', 'a.outside65=0;for(int r=0;r<14;r++)a.diag[r]=0;').replace('a.activeX=test?.8f:(lane==0?0.f:lane==1?.5f:.8f);','a.activeX=.8f;')
s=s.replace('reward+=2.f*bell(d/.044f);','reward+=2.f*bell(d/.044f);a.diag[6]+=2.f*bell(d/.044f);a.diag[7]+=edge_cost(l.x,l.y);').replace('reward+=apex_reward','a.diag[8]+=3.f+height_score(z);reward+=apex_reward')
s=s.replace('reward-=.004f*sq(sq(tauJ2/6.f));','''float jcost2=.004f*sq(sq(tauJ2/6.f));reward-=jcost2;
 int group=a.hits==0?0:a.hits<5?1:2;
 a.diag[group]+=jcost2;a.diag[group+3]+=1;a.diag[9]+=vib*.036f;a.diag[10]=fmaxf(a.diag[10],fabsf(tauJ2));
 a.diag[11]+=sq(tauJ2);a.diag[12]+=fabsf(tauJ2)>15.f?jcost2:0.f;
 a.diag[13]+=a.steps<=96?jcost2:0.f;''').replace('stats+i*34','stats+i*48').replace('row[0]=1;', 'for(int l=0;l<14;l++)row[34+l]=a.diag[l];row[0]=1;')
Path('audit.cu').write_text(s)
Path('audit_env.py').write_text(Path('../cudaenv.py').read_text().replace('alloc(34)','alloc(48)').replace('sim.so','audit.so'))
s=Path('test.py').read_text().replace('fft_env','audit_env')
s=s[:s.index('wave=t.')] +s[s.index('w=World'):]
s=s[:s.index('    assert lib.set_angles')]+'''    for tag in sys.argv[2:]:
        net.load_state_dict({k:t.from_numpy(v) for k,v in np.load(tag+".npz").items()})
'''+s[s.index('        w.reset(8513147);'):s.index('        np.savez')]+'''        np.save(tag+"-audit.npy",x)
        print(tag,x[:,1].mean())
run()
'''
Path('audit.py').write_text(s)
