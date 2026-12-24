"""Create a separate larger envelope, with no robot transport, for simulation."""
from pathlib import Path
import shutil
def write(name,s):
    Path('raised',name).write_text(s)
for f in 'arm.json views.json camera.py entry_gate.py fast.py grip.py'.split():
    shutil.copyfile(f,Path('raised',f))
write('arm.py',Path('sim_arm.py').read_text().replace('TCP_CAP=.40','TCP_CAP=.4*1.5').replace('JOINT_CAP=.75','JOINT_CAP=.75*1.5').replace('JOINT_ACCEL_SCALE=1.0','JOINT_ACCEL_SCALE=1.5'))
write('stroke.py',Path('stroke.py').read_text().replace('wide=False,e=.90','wide=False,e=.78').replace('(.37,3.2,.80)','(.37*1.5,3.2*1.5,.80*1.5)'))
write('train.py',Path('train.py').read_text().replace('accel=b.env.arm.limit.clone()', 'accel=b.env.arm.limit.clone()*1.5').replace('bins(accel,[4.5,5.,5.5,6.001])','bins(accel,[6.75,7.5,8.25,9.001])'))
s=Path('six.py').read_text().replace("parent_update=643","parent_update=int(Path('../origin').read_text())").replace('acceleration=fast.ACC_RANGE','acceleration=[1.5*x for x in fast.ACC_RANGE],tcp_cap=.60,joint_speed=1.125').replace('limits=b.env.arm.limit','limits=b.env.arm.limit*1.5')
s=s.replace('default=720','default=165').replace('default=48)','default=33)').replace('default=638211','default=778204').replace('default=80)','default=30)').replace('default=40)','default=20)').replace('45 if not k','25 if not k').replace('default=.000045','default=.000025')
write('six.py',s)
s=Path('launch.sh').read_text().replace('limit=720','limit=165')
s='\n'.join(l for l in s.splitlines() if 'sha256sum initial.npz' not in l)+'\n'
setup='''parent="$1"
test -e "$parent/finished"
test ! -e initial.npz
last=$(python3 -S -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["event"]=="finished"; print(r["best_update"])' "$parent/run/status.json")
cp "$parent/run/best.npz" initial.npz
cmp initial.npz "$parent/run/snapshots/$(printf 'u%07d.npz' "$last")"
echo "$last" >origin
'''
s=s.replace('mkdir -p cache','mkdir -p cache\n'+setup)
# Compare the versioned archives by tensor, since ZIP metadata can differ.
s=s.replace('cmp initial.npz "$parent/run/snapshots/$(printf \'u%07d.npz\' "$last")"', '''"$HOME/sorbonne-sim/.venv/bin/python" -B -c 'import numpy as n,sys; a=n.load("initial.npz"); b=n.load(sys.argv[1]); assert set(a)==set(b) and all(n.array_equal(a[k],b[k]) for k in a)' "$parent/run/snapshots/$(printf 'u%07d.npz' "$last")"''')
write('launch.sh',s)
