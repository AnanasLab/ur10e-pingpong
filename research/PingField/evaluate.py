from bench import *
from multiprocessing import get_context
def trial(spec):
    profile, k = spec
    return [run(k,*modes[i],profile=profile) for i in (0,9)]
if __name__=='__main__':
    jobs=[(profile,k) for k in range(100,164) for profile in ['speed','const']]
    data={'speed':[],'const':[]}
    with get_context('spawn').Pool(4) as worker:
        for spec, pair in zip(jobs,worker.imap(trial,jobs)):
            data[spec[0]].append(pair)
            if len(data[spec[0]])%16==0:
                print(spec,[score(r) for r in zip(*data[spec[0]])],flush=True)
                Path('paired.json').write_text(json.dumps(data))
