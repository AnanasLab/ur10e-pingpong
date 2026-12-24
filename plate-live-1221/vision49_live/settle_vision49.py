"""Read-only handover from the coarse servo session to the jaw measurement."""
from collections import deque
from time import monotonic
import json
from backends.stand.jog import stand

def wait_idle(folder):
    window=deque(maxlen=100)
    start=monotonic()
    count=0
    def report(state):
        row=window[-1]
        data=dict(state=state,elapsed=monotonic()-start,count=count,
                  peak_rad_s=float(max(max(abs(r['v'])) for r in window)),
                  span_s=float(row['controller_s']-window[0]['controller_s']),
                  age_s=monotonic()-row['received_s'])
        (folder/'handover.json').write_text(json.dumps(data))
        return data
    with stand.rtde() as stream:
        while True:
            r=stream.read()
            count+=1
            window.append(r)
            if not r['normal'] or r['running'] or r['safety_bits']!=1 or max(abs(r['offset']-stand.OFFSET))>.0001:
                report('mode_or_tcp')
                raise RuntimeError('После выравнивания изменился режим UR, активная программа или TCP')
            if monotonic()-start>4:
                data=report('timeout')
                raise RuntimeError(f"UR не подтвердил покой за 4 с. Пик {data['peak_rad_s']:.6g} рад/с, окно {data['span_s']:.3f} с, возраст {data['age_s']:.3f} с")
            if len(window)<window.maxlen:continue
            try:stand.idle(window)
            except RuntimeError:continue
            report('idle')
            return
