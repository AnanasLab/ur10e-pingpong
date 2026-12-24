from winter150 import *
b=Bench(episode(0));m=b.m;d=b.d
for wd in [.0396,.092,.081,.070,.060,.05,.042,.0396]:
 b.setwidth(wd);mj.mj_forward(m,d)
 print(wd,d.geom_xpos[b.ids[0]],d.ncon,set((m.geom(c.geom1).name,m.geom(c.geom2).name,round(c.dist,5)) for c in d.contact))
b.close()
