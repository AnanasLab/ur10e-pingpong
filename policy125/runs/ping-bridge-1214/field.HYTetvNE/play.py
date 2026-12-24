"""One operator-authorized rally, independent of the calibration replay runner."""
import json
import signal
import sys
import time
from pathlib import Path
import numpy as np
import stand
from adapter import Bridge, START_TOL, Q, feedback, DT
from home import Return, dist, preview_home
from execute import run_controller, warmup, sample, decision
from ball import LiveBall, DURATION, WAIT


class Setup:
    """One session, with an optional pre-approved path from the previous end pose."""
    def __init__(self, arm, start):
        self.arm = arm
        self.home = Return(start, rally=True) if dist(start) > START_TOL else None
        self.active = self.home or arm

    def reset(self, x):
        self.active.reset(x)

    @property
    def why(self):
        return self.active.why

    def drive(self, *args, **kwargs):
        return self.active.drive(*args, **kwargs)


def play(connect, pos, camera, destination, *, hardware, start):
    if hardware:
        raise RuntimeError('Offline timing study. URSim only.')
    from rhythm import Rhythm
    arm = Bridge(calibrated=True)
    arm.policy = Rhythm((.115,.4,15,.8,1.5))
    setup = Setup(arm, start)
    log, telemetry, setup_log = [], [], []
    ready = None
    rest = 0

    def observe(row):
        nonlocal rest
        item = sample(row)
        telemetry.append(item)
        rest = rest + 1 if item[1] < .001 and item[2] <= .001 else 0

    end = error = last_seq = braking = None

    def control(row, t):
        nonlocal braking, ready
        if stand.stopped():
            return camera.ball.finish('STOP')
        if last_seq is not None and row['ack'] != last_seq:
            return False
        if setup.active is setup.home:
            if t > setup.home.steps * DT + 1.:
                raise TimeoutError('Не завершён подготовительный ход')
            if setup.home.n < setup.home.steps or dist(row['q']) > START_TOL or rest < 25:
                return True
            arm.reset(feedback(row['q'], pos))
            setup.active = arm
        if ready is None:
            ready = t
        if t - ready > WAIT + DURATION + 1.:
            return camera.ball.finish('Истекло время попытки')
        if braking is None:
            packet = camera(row, t - ready)
            if packet is not None:
                return packet
            braking = t
        if t - braking >= .16 and not np.any(arm.controller.v):
            return None
        return 'brake'

    def report(row, x, goal, why):
        nonlocal last_seq
        last_seq = row['ack'] + 1
        if setup.active is setup.home:
            setup_log.append([row['t'], last_seq, goal.tolist()])
            return
        log.append(dict(decision(arm, row, goal, why), flight=camera.ball.flight))

    try:
        warmup(arm, pos)
        end = run_controller(connect, pos, setup, control, report, observe)
    except BaseException as exc:
        error = str(exc) or type(exc).__name__
        raise
    finally:
        arm.close()
        if setup.home is not None:
            setup.home.close()
        summary = dict(hardware=hardware, stopped=end is not None, error=error, pos=pos,
                       end_q=None if end is None else end['q'].tolist(), setup_steps=len(setup_log),
                       reason=camera.ball.reason, decisions=arm.calls, flights=camera.ball.flight,
                       steps=len(log), peak=max((r[1] for r in telemetry), default=0.))
        with destination.open('x') as f:
            json.dump(dict(summary=summary, log=log, rtde=telemetry, setup=setup_log), f, ensure_ascii=False)
        if end is None:
            print('Подтверждения остановки от UR нет. Проверь состояние на пульте.')
    print(f"Рука остановлена. {camera.ball.reason}. Дуг по камерам {camera.ball.flight}, решений {arm.calls}.")
    return summary


