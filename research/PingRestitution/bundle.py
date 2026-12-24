"""Offline package. Includes both original and modified simulator code and weights."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
root=Path('.')
files=set()
for spec in [
    '*.md','result.png','*.csv','*.py','*.npz','*.json','launch.sh','compare.sh',
    'raised/*.py','raised/*.json','raised/initial.npz','raised/launch.sh','raised/remote/origin',
    'profiles/*.npz','profiles/*.log','limits/*/stats.json','limits/*/*.npz','replays/*/*.npz','replays/*/summary.json',
    'stress/*/*.npz','stress/*/summary.json','*.log']:
    files.update(root.glob(spec))
for path in [Path('remote'),Path('raised/remote')]:
    for spec in ['*.csv','*.txt','finished','deadline','run/*.json','run/*.jsonl','run/*.npz','run/*.pt','run/snapshots/*.npz']:
        files.update(path.glob(spec))
files.discard(Path('stroke_base.py'))
with ZipFile('../PingRestitution.zip','w',compression=ZIP_DEFLATED) as z:
    for p in sorted(files):
        z.write(p,'PingRestitution/'+str(p))
    z.writestr('PingRestitution/SHA256SUMS',''.join(sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in sorted(files)))
with ZipFile('../PingRestitution.zip') as z:
    assert not z.testzip()
    print(len(z.namelist()),Path('../PingRestitution.zip').stat().st_size)
