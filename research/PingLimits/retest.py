"""Evaluate the second checkpoint in the native simulator."""
from probe import np,os,sys,ctrl,select,one,Night,json,sweep

def paired(part,n,half=False):
    os.environ['PING_LOFT']='1'
    m=dict(np.load("more-best.npz"))
    s=Night(0,"")
    with open(('half%d.jsonl' if half else 'retest%d.jsonl')%part,'w') as f:
        for seed in range(200001+part,200001+n,4):
            for name in (['half'] if half else ['orig','wide']):
                select(name)
                for contact in ['random','d65']:
                    rec=one(s,seed,contact,name,m,None)
                    print(json.dumps(rec),file=f,flush=True)
    s.ref.close()
    s.task.close()
if __name__=='__main__':
    backup=ctrl.ACC.copy()
    try:
        if len(sys.argv)==1:sweep()
        else:paired(int(sys.argv[1]),int(sys.argv[2]),'--half' in sys.argv)
    finally:
        ctrl.ACC[:]=backup
