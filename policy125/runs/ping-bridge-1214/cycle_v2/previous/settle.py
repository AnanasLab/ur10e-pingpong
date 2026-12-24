"""Wait only for residual velocity after the executor confirmed a stopped session."""
from collections import deque
from time import monotonic
import numpy as np
from jog.stand import OFFSET, idle, rtde

def settled(stop, timeout=2.0):
    with rtde() as stream:
        start=monotonic()
        window=deque(maxlen=100)
        count=0
        last_busy=0
        peak=0.0
        while True:
            r=stream.read()
            now=monotonic()
            count+=1
            if stop():raise RuntimeError('STOP')
            if r['running'] or not r['normal'] or r['safety_bits']!=1:
                raise RuntimeError(f"UR running={r['running']} mode={r['mode']} safety={r['safety_bits']}")
            if not np.isfinite(np.r_[r['v'],r['q'],r['offset'],r['controller_s'],r['received_s']]).all() or max(abs(r['offset']-OFFSET))>.0001:
                raise RuntimeError('Invalid telemetry or TCP offset')
            if now-r['received_s']>.04 or (window and r['controller_s']<=window[-1]['controller_s']):
                raise RuntimeError('Stale RTDE data')
            window.append(r)
            peak=max(peak,float(max(abs(r['v']))))
            # A non-idle sample restarts the dwell. Only idle() may accept a window.
            if max(abs(r['v']))>1e-4:last_busy=count
            if now-start>timeout:
                raise TimeoutError(f'No stationary window in {timeout}s, peak={max(max(abs(a["v"])) for a in window):.6g} rad/s')
            if len(window)<100:continue
            if r['controller_s']-window[0]['controller_s']>.21:
                raise RuntimeError('RTDE gap during settling')
            if count-last_busy<100:continue
            idle(window)
            print(f'Покой подтверждён за {now-start:.3f} с ({count} отсчётов, пик за ожидание {peak:.6g} рад/с)')
            return r
