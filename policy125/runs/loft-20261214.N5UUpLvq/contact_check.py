"""Sensitivity of the upward stroke to contact damping in the same environment."""
from bench import *
def check(d,source='proxy',n=4,first=0):
    select('high');rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    with Task(False,d=d,width=.0285) as task:
        wrap(task)
        if source=='rgb':
            from sensor import render_on
            render_on(task,('wrist',))
        for j in range(first,first+n):
            r=trial(task,rows[j],Loft(),20,source)
            if source=='rgb':
                root=Path(f'damp{d}');root.mkdir(exist_ok=True)
                np.savez_compressed(root/f'{j}.npz',**r)
            print(d,j,r['stop'],np.round(r['h']*100).astype(int),flush=True)
if __name__=='__main__':
    check(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
