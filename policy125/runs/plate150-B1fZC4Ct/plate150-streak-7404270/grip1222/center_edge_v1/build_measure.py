from pathlib import Path
src=Path('sim.cu').read_text()
src=src.replace(' History obs;', ' float radiusSum,edgeCount,firstEdge,firstRadius,firstTenEdge,firstTenN; History obs;')
src=src.replace(' a.peak=-1;a.lastHit=', ' a.radiusSum=a.edgeCount=a.firstEdge=a.firstRadius=a.firstTenEdge=a.firstTenN=0; a.peak=-1;a.lastHit=')
src=src.replace('reward-=edge_cost(l.x,l.y);','''reward-=edge_cost(l.x,l.y);
          float extent=fmaxf(fabsf(l.x),fabsf(l.y));
          a.radiusSum+=extent;a.edgeCount+=extent>=.050f;
          if(a.hits==1){a.firstEdge=extent>=.050f;a.firstRadius=extent;}
          if(a.hits<=10){a.firstTenEdge+=extent>=.050f;a.firstTenN++;}''')
src=src.replace('row[24]=a.par[14];row[25]=a.par[1];','''row[16]=a.hits;row[17]=a.radiusSum;row[18]=a.edgeCount;row[19]=a.firstEdge;row[20]=a.firstRadius;row[21]=a.firstTenEdge;row[22]=a.firstTenN;row[24]=a.par[14];row[25]=a.par[1];''')
src=src.replace('if(a.nb>=10||a.steps>=600','if(a.nb>=50||a.steps>=2400').replace('end>a.par[1]+11.0f','end>a.par[1]+41.0f')
Path('measure.cu').write_text(src)
Path('measure_env.py').write_text(Path('cudaenv.py').read_text().replace('./sim.so','./measure.so'))

