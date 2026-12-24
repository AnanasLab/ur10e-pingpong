"""Package only the source and measured runs referenced in the report."""
from pathlib import Path
import zipfile,hashlib,sys
from analyse import GROUPS
out=Path('../PingDelay.zip')
names='README.md results.md PingRandom.mp4 PingDelay.mp4 background.webp material.csv trials.csv focal.npz cal_single.txt net_mono_6.npz arcs.csv episodes.csv native.csv summary.csv'.split()
files=[Path(f) for f in names]
files.extend(p for glob in ('*.py','*.sh') for p in Path('.').glob(glob) if p.name not in ('pilot.py','run_gpu.sh'))
for tag in GROUPS+['start','old25','old45','grid25','grid45','diagnosis','sweep','color','clear']:
    files.extend(p for p in Path(tag).rglob('*') if p.is_file() and not p.name.startswith('.'))
    if Path(tag+'.log').exists():files.append(Path(tag+'.log'))
files=sorted(set(files))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
Path('SHA256SUMS').write_text(''.join(f'{sha(f)}  {f}\n' for f in files))
files.append(Path('SHA256SUMS'))
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for f in files:
        z.write(f,'PingDelay/'+str(f),compress_type=zipfile.ZIP_STORED if f.suffix in ('.webp','.mp4','.npz') else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    assert len(set(n.casefold() for n in z.namelist()))==len(files)
    print(out,len(files),out.stat().st_size,sha(out))
