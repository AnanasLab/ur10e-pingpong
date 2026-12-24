from pathlib import Path
src=Path('long.cpp').read_text()
src=src.replace(' if(a.started<0)return;', ''' if(a.started<0)return;
 // Keep the 60 Hz and 125 Hz grid phases intact, avoid float timestamp drift.
 if(a.ct>=2000){
    a.ct-=1000;a.tick-=480;
    a.par[1]-=8;a.lastHit-=8;a.applyTime-=8;
    History& hh=a.obs;
    hh.last.t-=8;hh.lastRise-=8;hh.cross-=8;hh.stamp-=8;
    for(auto &e:hh.points)e.t-=8;
    for(auto &e:hh.past)e.t-=8;
    for(auto &e:hh.fifo){e.ready-=8;e.t-=8;}
 }
''')
src=src.replace('if(mode&1) a.face=', '''if(mode&16){
  V n=a.face.z;
  float angle=acosf(clip(n.z,-1,1));
  float d=fmaxf(0,angle-.008726646f);
  if(d>0){
    V axis=n.cross({0,0,1}).unit();
    auto turn=[&](V v){return v*cosf(d)+axis.cross(v)*sinf(d)+axis*(axis.dot(v)*(1-cosf(d)));};
    a.face={turn(a.face.x),turn(a.face.y),turn(a.face.z)};
  }
 }
 if(mode&1) a.face=''')
src=src.replace('extern "C" int bytes()', '''extern "C" void current(S*s,int n,float*out){
 for(int i=0;i<n;++i){out[i]=s[i].nb;out[n+i]=s[i].good;}
}
extern "C" int bytes()''')
Path('steady.cpp').write_text(src)
Path('steadyenv.py').write_text(Path('hostenv.py').read_text().replace('./long.so','./steady.so'))

