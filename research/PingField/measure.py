from contacts import *
from ball import wrist,Ball
from tracker import RallyTrack
import torch
torch.set_num_threads(1)

def observe(r,short):
    tr=RallyTrack(short=short)
    b=Ball()
    seq=[]
    origin=r.start-r.rows[0]['start']
    q_at=r.time(np.array([a['q'] for a in r.log]))
    for a,tm in zip(r.rows,r.vt):
        if tm<0:continue
        items=[v for v in a['items'] if v[1]>=origin]
        trk=tr.update(items,a['time']-a['start'],wrist(q_at(tm-.07),181))
        data=dict(time=tm,track=trk,flight=tr.flight)
        seq.append(data)
        if not b.reason:b.read(data,tm,0.)
    return seq,b
if __name__=='__main__':
    trials=[]
    for i,p in enumerate(paths):
        r=Run(p)
        for new in (False,True):
            data,b=observe(r,new)
            val=[a for a in data if a['track'] and a['track'][10]]
            print(p.name,new,b.flight,'valid',len(val),'contacts',np.round([max(row['track'][8]+row['time'] for row in val if row['flight']==j) for j in range(1,b.flight+1)],4))
            if i and not new:
                assert b.flight==r.ft.max()
            if new and i:
                trials.append(data)
    Path('lab/optical_trials.json').write_text(json.dumps(trials,allow_nan=False))
