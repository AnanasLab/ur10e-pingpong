import json,sys
from pathlib import Path
for folder in sys.argv[1:]:
    count=0
    for i in range(1,6):
        d=json.loads((Path(folder)/f'trial{i}.json').read_text())
        s=d['summary']
        rows=d['rtde']
        goals=[f['seq'] for f in d['log']]
        ack={r[3] for r in rows}
        assert s['stopped'] and not s['hardware'] and s['decisions']>=12
        assert len(set(goals))==len(goals)==s['steps'] and set(goals)<=ack
        assert len(rows)>=25 and all(r[1]<.001 and r[2]<=.001 for r in rows[-25:])
        assert rows[-1][4:]==[2,False]
        count+=len(goals)
        print(folder,i,s['decisions'],len(goals),round(s['peak']*1000,2))
    print('confirmed',count)
