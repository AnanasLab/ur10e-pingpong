"""Consume only current camera packets. No simulator or trial data in this loop."""
import json
import time
from collections import deque
import numpy as np
from model import cfg, ZERO, poses
from adapter import feedback
from stream import publish

WAIT = 35.
DURATION = 5.


def wrist(q, pos):
    tcp = poses(feedback(q, pos))['tcp'].copy()
    tcp[:3, 3] -= tcp[:3, :3] @ np.asarray(cfg['links'][8])[:3, 3] + ZERO
    return (tcp @ np.asarray(cfg['wrist']))[:3].tolist()


class Ball:
    """A single feed. Start on a passive rebound, stop after a lost flight."""
    def __init__(self):
        self.first = self.hit = None
        self.last = -float('inf')
        self.flight = 0
        self.reason = ''

    def finish(self, reason):
        self.reason = reason
        return None

    def read(self, data, now, armed):
        if self.reason:
            return None
        if self.first is None and now - armed > WAIT:
            return self.finish('За время ожидания не было отскока')
        if self.first is not None and now - self.first >= DURATION:
            return self.finish('Окно попытки завершено')
        if self.hit is not None and now - self.hit > .16:
            return self.finish('После прогнозируемого контакта нет новой дуги')
        ts = data['time']
        if not 0 <= now - ts <= .045 or ts < self.last:
            return self.finish('Прервался поток камер')
        if ts == self.last or ts < armed:
            return False
        self.last = ts
        track = data['track']
        if track is None:
            return False if self.first is None else self.finish('Трекер потерял шарик')
        if len(track) != 11 or not np.isfinite(track).all():
            return self.finish('Некорректное наблюдение')
        if track[10]:
            if self.first is None:
                self.first = ts
            self.hit = ts + track[8]
            self.flight = data['flight']
        if self.first is None:
            return False
        # The policy sees the same missing-observation token as in training.
        return (ts - self.first, track)


class LiveBall:
    def __init__(self, root, pos):
        self.root = root
        self.pos = pos
        self.ball = Ball()
        self.armed = None
        self.poses = deque(maxlen=14)

    def __call__(self, row, elapsed):
        now = time.monotonic()
        self.poses.append((now, row['q']))
        q = min(self.poses, key=lambda item: abs(now - .070 - item[0]))[1]
        publish(self.root/'pose.json', wrist(q, self.pos))
        if self.armed is None:
            self.armed = now
            publish(self.root/'armed.json', now)
            print('ГОТОВ. Жду первый отскок, до 35 с.', flush=True)
        data = json.loads((self.root/'packet.json').read_bytes())
        return self.ball.read(data, time.monotonic(), self.armed)
