from wrist_load import *
results=json.loads(Path('load_results.json').read_text())
for ms in (120,108):
 x=np.load('ur10/%d.npy'%ms)
 assert abs(np.diff(x[:,0])-.002).max()<1.e-10
 results[str(ms)]=run(str(ms),x[:,1:7],x[:,7:13])
Path('load_results.json').write_text(json.dumps(results,indent=2))
