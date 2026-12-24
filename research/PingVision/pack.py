from pathlib import Path
import ast,zipfile,hashlib,os,subprocess,tempfile,sys
import numpy as np
root=Path(__file__).resolve().parent
os.chdir(root)
items=[]
for spec in ['*.py','*.sh','common/*.py','*.md','counts.json','arm.json','views.json','modes.jsonl','input.npz','ground.npz','oracle-only.npz','ideal.*','preview*.jpg','vision.pt','vision.sha256','pose.npz','demo-*.jpg','preview.mp4','ledger','eval/*.json','eval/*.csv','eval/*.npz','sides/eval/*.npz','sides/eval/*.json','policy.npz','real-neg.log','logs/*.log','logs/*.csv','runs/nano/results.csv','runs/nano/args.yaml']:
    items+=sorted(p for p in root.glob(spec) if p.name!='grab.sh' and p.is_file())
assert len(set(items))==len(items)
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
archive=root.parent/'PingVision.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in items:z.write(p,'PingVision/'+str(p.relative_to(root)))
    z.writestr('PingVision/SHA256SUMS',''.join(h(k)+'  '+str(k.relative_to(root))+'\n' for k in items))
with tempfile.TemporaryDirectory() as d,zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    z.extractall(d)
    r=Path(d)/'PingVision'
    for k in items:
        out=r/k.relative_to(root)
        assert h(out)==h(k)
        if out.suffix=='.py':ast.parse(out.read_text())
        if out.suffix=='.sh':subprocess.run(['bash','-n',str(out)],check=True)
    subprocess.run([sys.executable,'-B','oracle_check.py'],cwd=r,check=True,stdout=subprocess.DEVNULL)
    a=np.loadtxt(r/'ideal.csv',skiprows=1,delimiter=',')
    assert a.shape==(400,14) and np.isfinite(a).all()
    subprocess.run([sys.executable,'-B','compare_sides.py'],cwd=r,check=True,stdout=subprocess.DEVNULL)
    import json
    live=json.loads((r/'eval/paired.json').read_text())['test']['RGB_corrected']
    assert live['both']==live['n']==32
    out=subprocess.check_output([sys.executable,'-B','use.py','input.npz','--calibration'],cwd=r,text=True)
    c=json.loads(out[out.index('{'):])['calibration']
    ref=json.loads((r/'eval/speed.json').read_text())['api']['output']
    assert np.isclose(np.linalg.norm(c['normal_uvn']),1)
    assert np.max(np.abs(np.array(c['tilt_components_deg'])-ref[:2]))<.05
    assert np.linalg.norm(np.array(c['offset_mm'])-ref[2:])<.4
    print('CPU inference from packaged files OK')
print(archive,len(items),archive.stat().st_size,h(archive))
