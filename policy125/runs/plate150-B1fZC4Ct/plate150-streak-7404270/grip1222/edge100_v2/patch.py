from pathlib import Path
def patch(path,changes):
 p=Path(path);s=p.read_text()
 for a,b in changes:
  assert a in s,a
  s=s.replace(a,b)
 p.write_text(s)
patch('sim.cu',[('a.nb>=10','a.nb>=100'),('a.nb<10','a.nb<100'),('heights+i*10','heights+i*100'),('a.steps>=600','a.steps>=4800'),('+11.0f','+81.0f'),('prior==9 && good==9','prior==99 && good==99'),
('float tangent;', 'float tangent,spinCarry;'),
('a.tangent=uni(r)<.25f?C.contact[5]:.032f+.368f*uni(r);','''// Interior fit, k capped at sticking. Keep grip-level uncertainty.
 a.tangent=.30f+.10f*uni(r);
 a.spinCarry=.22f+.48f*uni(r);'''),
('V n=f.B.z;V spot=', '''// Effective normal bias relative to measured grip, in world axes.
     // Include live +0.4/+0.8 deg correction once, as equivalent normal only.
     float comp=a.impacts ? .8f : .4f;
     V n=(f.B.z+V{(comp-1.397074f)*.017453293f,-.426387f*.017453293f,0}).unit();V spot='''),
('V launch=local','a.w=a.w*a.spinCarry;\n       V launch=local')])
patch('cudaenv.py',[('heights=alloc(10)','heights=alloc(100)'),('ten_ge25=', 'hundred=int((a[:,1]>=100).sum()),hundred_ge25='),('range(140)','range(1000)')])
patch('train_cuda.py',[("objective='edge_v1'","objective='edge100_v2',bounce_cap=100"),('range(70)','range(500)'),('ten_ge25','hundred_ge25'),('a[:,1]==10','a[:,1]==100'),('a[:,7]>=600','a[:,7]>=4800'),("score=result['ten'],","score=result['mean'],result['hundred'],"),('step%20==0','step%40==0')])
patch('measure.py',[('range(125)','range(250)'),('n50=int','n100=int((a[:,1]>=100).sum()),n50=int'),('>=2400','>=4800')])
patch('fit_xy.py',[('for p in [[0,0,float(np.load(sys.argv[1]+\'/contact.npy\').flatten()[-1]),1],x,[*x[:3],1]]:',"""_,xx,yy,_,e,w,s,_,_=np.load(sys.argv[1]+'/contact.npy').T
k0=np.median(s[(abs(xx)<.059)&(abs(yy)<.071)&(abs(w-e)<.055)])
for p in [[0,0,k0,1],x,[*x[:2],.35,.46]]:""")])
p=Path('build_measure.py');p.write_text(''.join(l for l in p.read_text().splitlines(True) if 'a.nb>=10' not in l))

