"""Run inside the isolated URSim harness through its Unix socket relay only."""
from pathlib import Path
import sys
import json
import numpy as np
from execute import simulate
from repeat import Q, parse, plan, run_series


def main():
    root, dest = map(Path, sys.argv[1:3])
    assert all((root / str(port)).is_socket() for port in (30002,30004))
    state = dict(q=Q, v=np.zeros(6), running=False)
    for name,args in [('mixed',['4']),('fixed',['2','--trial','4']),('last',['1','--trial','5'])]:
        seq, _ = parse(args)
        plan(181, state, seq)
        state = run_series(simulate(root),181,state,seq,dest/name,False)
        events = [json.loads(line) for line in (dest/name/'series.jsonl').read_text().splitlines()]
        assert len(events)==seq.count and all(e['complete'] for e in events)
        for event in events:
            log=json.loads((dest/name/(event['log']+'.json')).read_text())
            assert log['summary']['stopped'] and not log['summary']['hardware']
            assert set(r['seq'] for r in log['log']) <= set(r[3] for r in log['rtde'])


if __name__=='__main__':
    main()
