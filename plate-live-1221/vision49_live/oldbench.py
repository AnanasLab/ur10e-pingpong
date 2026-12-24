from pathlib import Path
src=Path('vision49_live/replay49.py').read_text()
s=src.replace("real-17979473*","real-1797886*").replace(' read(d);get()',""" if d.name[11:15] not in ['6126','6200','6313','6352']:continue
 read(d);get()""")
s=s[:s.index(' hits=np.array')]+""" hits=np.array([i for i in hits if p[np.argmin(abs(p[:,0]-i)),3]<.30])
 if len(hits)<2:continue
"""+s[s.index(' obs=rays()'):]
s=s.replace("  assert isinstance(r.filter,Ballistic)","  old=__import__('plate_ballistic').Ballistic(r.filter.delta,O)\n  assert isinstance(r.filter,Ballistic)").replace("   if r.filter.plan",'''   if not hasattr(old,"last"):
    old.last=None
   if r.filter.plan''')
s=s.replace('  r.epoch=', '  r.epoch=')
s=s.replace('  src.i=0','  src.i=0; baseplans=[]; newpush=r.filter.push\n  def both(rays,hit):\n   old.push(rays,hit)\n   return newpush(rays,hit)\n  r.filter.push=both')
s=s.replace('   if r.filter.plan is not None:',"""   if old.plan is not None:
    pos,v,stamp,cross,dest,incoming=old.plan
    baseplans.append([tm,old.flight,stamp,cross,*dest,*v,incoming])
   if r.filter.plan is not None:""").replace("('original',fc)","('original',np.asarray(baseplans))").replace("(arr[:,1]==i)","(arr[:,0]>hits[i-1])")
exec(s)
