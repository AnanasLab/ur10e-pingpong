from pathlib import Path
def edit(f,*pairs):
 p=Path(f+'.py');s=p.read_text()
 for a,b in pairs:
  assert a in s,a
  s=s.replace(a,b)
 p.write_text(s)
edit('drive',('tilt=np.zeros(2))','tilt=np.zeros(2),xy=None)'),
('    acc=np.clip','''    if xy is not None:
        cmd[:2]=v0[:2]+np.clip(xy-v0[:2],-.85*DT,.85*DT)
    acc=np.clip'''))
edit('forecast',('    return (np.tanh','''    if x.ndim==1:
        h=np.tanh(np.einsum("i,ij->j",(x-xm)/xs,A)+b)
        return (np.einsum("i,ij->j",h,B)+c)*ys+ym
    return (np.tanh'''))
edit('policy',('self.started=-1.','self.started=-1.;self.xy=None;self.aim=None;self.lead=None'),
("self.method!='pd'","self.method not in ('pd','track','hybrid')"),
("if self.method=='mlp':\n                result=",'''if self.method in ('mlp','hybrid'):
                # A duration constant in training carries no timing information when the clock phase changes.
                X[self.w[1]<2.e-6]=self.w[0][self.w[1]<2.e-6]
                result='''),
('            self.pred.append','''            self.aim=dest.copy();self.lead=t+tau
            self.pred.append'''),
('        if self.method!=\'level\':','''        if self.method in ('hybrid','track'):
            # Start translating while the first observations are still arriving.
            dest=latest[:2]+.14*v[:2]
            if self.method=='hybrid' and self.lead is not None and self.lead>now and self.lead-t<.24:
                dest=dest*.45+self.aim*.55
            self.xy=(dest, v[:2])
        if self.method!='level':'''),
('        return issue(c,o,round(now/DT)+1,1.45,self.tilt),.0285','''        speed=None
        if self.xy is not None:
            pos,vel=self.xy
            from drive import tool
            speed=np.clip((pos*.82-(tool(c)-P)[:2])*6+.22*vel,-.19,.19)
        return issue(c,o,round(now/DT)+1,1.45,self.tilt,speed),.0285'''))
