from pathlib import Path
import shutil
root=Path('twin_v2')
src=Path('real.py').read_text()
if 'relative_plate' in src:raise SystemExit('already applied')
backup=root/'pre_rail_real.py'
if not backup.exists():backup.write_text(src)
assert backup.read_text()==src
src=src.replace('def locate(source,q,path):','def locate(source,q,path,*,aligned=False):').replace('estimates=[];last=', 'frames=[];estimates=[];last=').replace('            estimates.append((x,R,err))','            estimates.append((x,R,err))\n            if aligned:frames.append(imgs)')
i=src.index("    print('Пластина")
src=src[:i]+'''    if aligned:
        from relative_plate import correct_normal
        side=[None]+[np.median([seq[j] for seq in frames],axis=0).astype(np.uint8) for j in (1,2)]
        before=R.copy()
        R=correct_normal(side,R)
        np.savez(path/'alignment.npz',initial=before,corrected=R,frames=len(frames))
        print('Наклон по боковым кромкам, град',round(tilt(R),2))
'''+src[i:]
src=src.replace("neutral,mount=locate(source,row['q'],path)","neutral,mount=locate(source,row['q'],path,aligned=True)")
assert src.count('aligned=True')==1
compile(src,'real.py','exec')
for f in ['relative_plate.py','rail_refs.npz']:shutil.copy2(root/f,f)
Path('real.py.rail.tmp').write_text(src)
Path('real.py.rail.tmp').replace('real.py')

