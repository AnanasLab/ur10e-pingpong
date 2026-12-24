"""Feed recorded detections at URSim time. No hardware path."""
from pathlib import Path
from execute import simulate
from ball import Ball
from play import play, preview_home, dist
from adapter import Q, D
import sys, json, time

class ReplayBall:
    def __init__(self, seq):
        self.ball = Ball()
        self.i = 0
        self.seq = seq
    def __call__(self, row, t):
        while self.i < len(self.seq) and self.seq[self.i]['time'] <= t:
            self.i += 1
        if not self.i:
            return False
        return self.ball.read(self.seq[self.i-1], t, 0.)

def main(root, dest):
    assert all((root/str(p)).is_socket() for p in (30002,30004))
    connect = simulate(root)
    import numpy as np
    from sorbonne_control.control import ACC
    saved = ACC.copy()
    records = json.loads((D/'optical_trials.json').read_text())
    for i, trial in enumerate(records + records,1):
        profile = 90 if i<=len(records) else 80
        if i == 1:
            start = Q
        else:
            import numpy as np
            start = np.array(summary['end_q'])
            preview_home(start, 181)
        path = dest/f'play-{i}.json'
        summary = play(connect,181,ReplayBall(trial),path,hardware=False,start=start,profile=profile)
        print(i,profile,summary['peak'],summary['flights'],summary['stopped'])
        assert np.array_equal(saved,ACC) and summary['profile']==profile
        d=json.loads(path.read_text())
        assert summary['stopped'] and summary['decisions'] > 0
        assert {r['seq'] for r in d['log']} <= {r[3] for r in d['rtde']}
        assert summary['peak']<.097
        assert (i == 1) == (summary['setup_steps'] == 0)
        assert {r[1] for r in d['setup']} <= {r[3] for r in d['rtde']}
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
