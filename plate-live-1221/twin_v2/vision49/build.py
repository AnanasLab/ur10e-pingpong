from pathlib import Path
w=Path('twin_v2/vision49')
s=Path('twin_v2/grip49/test.py').read_text().replace("work=root/'grip49'","""work=root/'vision49'
 sys.path.insert(0,str(work))
 from pipe49 import sock,read
 rgb=sock('rgb');rf=rgb.makefile('rb')
 net=sock('det');nf=net.makefile('rb')""").replace("open(work/'poses.json')","open(root/'grip49/poses.json')").replace("index%4==int(os.environ['WORKER']) and ","").replace("  incoming0=", """  rp=np.random.default_rng(122249+index)
  x=origin+np.array([0,0,.32])+rp.uniform(-1,1,3)*[.015,.015,.03]
  vel=rp.uniform(-1,1,3)*[.04,.04,.05]
  omega=rp.uniform(-2,2,3)
  vision=[]
  net.sendall(np.full(19,-2.).tobytes())
  incoming0=""").replace("int(tag)","int(tag)+index").replace('incoming=incoming0','incoming=incoming0,vision=vision')
i=s.index('    rays=[]');j=s.index('    pending.append',i)
s=s[:i]+"""    links=last(fk(q,pre));W=links['tool0'].copy()
    W[:3,3]+=W[:3,:3]@off;W[:3,:3]=W[:3,:3]@B
    rgb.sendall(np.r_[q,pre,W.flatten(),x].astype('d').tobytes())
    ts=t-delta
    net.sendall(np.r_[ts,cameras(links)['wrist'].flatten()].astype('d').tobytes()+read(rf,3*352*352*3,'B').tobytes())
    a=read(nf,38)
    rays=[(ts[j],j,row[:3],row[3:]) for j,row in enumerate(a[15:33].reshape(3,6)) if np.isfinite(row).all()]
    hit=None if np.isnan(a[33]) else (a[33],a[34:37],bool(a[37]))
    obs_count+=int(hit is not None)
    vision.append(np.r_[t,x,wait,a[:15],a[33:],q])
    if index==0 and tick%30==0:print('FRAME',tick,len(rays),decisions,flush=True)
"""+s[j:]
(w/'sim.py').write_text(s)
