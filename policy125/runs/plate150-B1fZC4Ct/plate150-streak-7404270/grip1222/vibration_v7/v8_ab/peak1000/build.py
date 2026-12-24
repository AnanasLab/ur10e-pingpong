from pathlib import Path
p=Path("fft.cu")
s=p.read_text()
s=s[:s.index(" if(a.samples<1125)")]+s[s.index(" a.samples++;"):]
s=s.replace('a.nb>=100||a.steps>=4800','a.nb>=CAP||a.steps>=480*CAP').replace('a.par[1]+81.0f','a.par[1]+CAP*1.f+1.f')
s=s.replace('       if(a.impacts++', '''       if(a.impacts<CAP+4){
         float *r=waveform+(blockDim.x*blockIdx.x+threadIdx.x)*STRIDE+100+10*a.impacts;
         r[0]=a.lastHit;r[1]=l.x;r[2]=l.y;r[3]=rim;r[4]=launch.x;r[5]=launch.y;r[6]=launch.z;r[7]=a.nb;r[8]=a.active;r[9]=local.z;
       }
       if(a.impacts++''')
s=s.replace(' a.loadpeak[0]=fmaxf', ''' float *logp=waveform+(blockDim.x*blockIdx.x+threadIdx.x)*STRIDE;
 for(int k=0;k<2;k++){
    V vec=k?force:mom;
    if(vec.sq()>a.loadpeak[k]){
     float *r=logp+32*k;
     r[0]=a.ct*.008f;r[1]=a.samples*.008f;r[2]=a.hits;r[3]=a.impacts;r[4]=a.nb;r[5]=a.obs.cross-r[0];r[6]=r[0]-a.obs.stamp;
     r[7]=a.obs.dest.x;r[8]=a.obs.dest.y;r[9]=a.x.x;r[10]=a.x.y;r[11]=a.x.z;
     EACH{
       r[12+j]=qa[j];
       int o=k?111:129;
       V part=V{m[o+j],m[o+6+j],m[o+12+j]}*qa[j];
       if(!k)part=part+(V{m[111+j],m[117+j],m[123+j]}*a.q[j]).cross({0,0,9.81f});
       r[18+j]=part.dot(vec)/vec.len();r[24+j]=a.v[j];
     }
     r[30]=a.obs.hits;r[31]=vec.len();
    }
 }
 int phase=a.hits==0?0:(a.hits<5?1:(a.hits<100?2:3));
 logp[64+phase]=fmaxf(logp[64+phase],mom.len());
 logp[68+phase]=fmaxf(logp[68+phase],force.len());
 a.loadpeak[0]=fmaxf''')
s=s.replace('    row[0]=1;', '''    float *rec=waveform+i*STRIDE;
    rec[72]=end;rec[73]=a.x.z<actual(fk(m,a.q,a.v,true),a).p.z-.078f;
    rec[74]=a.par[2];rec[75]=a.par[3];rec[76]=a.par[4];rec[77]=a.par[5];rec[78]=a.par[6];
    rec[79]=a.obs.hits;rec[80]=a.obs.stamp;rec[81]=a.x.x;rec[82]=a.x.y;
    row[0]=1;''')
p.write_text('#define STRIDE (100+10*(CAP+4))\n'+s)
p=Path("test.py")
s=p.read_text().replace("n=8192","cap=int(sys.argv[1]);n=8192 if cap==100 else 1000").replace('t.empty((n,1125,6)','t.empty((n,100+10*(cap+4))').replace("network('final.npz')","network('free_best.npz')").replace("ref=np.load(\"final-case0.4_0.8.npy\")","ref=np.load('ref.npy')[:n]").replace('sys.argv[1:]','["free_best"]').replace('wave.fill_(float("nan"))','wave.zero_()').replace('for i in range(250):g.replay()','''for i in range(250 if cap==100 else 3100):
            g.replay()
            if i%100==99 and w.stats[:,0].min().item()==1:break''')
s=s[:s.index('        y=wave')]+'''        np.savez('run%d.npz'%cap,x=x,w=wave.cpu().numpy())
        print(cap,x[:,1].mean(),(x[:,1]>=cap).sum(),(ref[:,1]!=np.minimum(x[:,1],100)).sum(),time.time()-st)
run()
'''
p.write_text(s)
