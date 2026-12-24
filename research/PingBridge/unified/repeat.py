"""Supervised dry strokes. Count selects series length, --trial pins one recording."""
import argparse
import json
import signal
import sys
import time
import uuid
from dataclasses import dataclass

import numpy as np
from adapter import D, Q, Replay, feedback, START_TOL
from adapter import Bridge
from execute import run_controller, warmup, decision, sample
import stand as s

from home import RETURN_STEPS, RETURN_ENVELOPE, dist, Return


@dataclass(frozen=True)
class Series:
    count: int
    trial: int | None
    available: int

    def __iter__(self):
        for i in range(self.count):
            yield self.trial if self.trial is not None else 1 + i % self.available

    def distinct(self):
        if self.trial is not None:
            return (self.trial,)
        return range(1, min(self.count, self.available) + 1)

    def describe(self):
        ids = ', '.join(map(str, self.distinct()))
        order = 'по кругу' if self.count > len(self.distinct()) else 'по порядку'
        return f'Взмахов без мяча — {self.count}. Записи {ids} ({order}). После каждого взмаха возврат.'


def parse(argv=None):
    available = len(json.loads((D / 'trials.json').read_text()))
    p = argparse.ArgumentParser(description='Серия взмахов по записанным наблюдениям с возвратом.')
    p.add_argument('count', type=int, help='число физических взмахов')
    p.add_argument('--trial', type=int, choices=range(1, available + 1),
                   help='повторять одну запись вместо перебора по кругу')
    p.add_argument('--preview', action='store_true', help='только расчёт без подключения к роботу')
    a = p.parse_args(argv)
    if a.count <= 0 or available == 0:
        p.error('Нужны положительное число взмахов и записи наблюдений')
    return Series(a.count, a.trial, available), a.preview


def inspect(r, expected):
    s.check_idle(r)
    if not np.isfinite(r['q']).all() or dist(r['q'], expected) > START_TOL:
        raise RuntimeError('Поза отличается от проверенной')
    if dist(r['q']) > RETURN_ENVELOPE:
        raise RuntimeError('За пределами траектории возврата')


def preview(r, pos, expected):
    inspect(r, expected)
    if dist(r['q']) <= START_TOL:
        return r
    p = Return(r['q'])
    try:
        p.reset(feedback(r['q'], pos))
        for _ in range(RETURN_STEPS):
            p.drive(p.controller.x, p.controller.v[:6], True)
        if dist(p.controller.x[:6]) > START_TOL:
            raise RuntimeError('Return failed preview')
        return dict(r, q=p.controller.x[:6].copy())
    finally:
        p.close()


def initial_pose(row, pos):
    """Allow recovery from a previous confirmed dry stroke, including older logs."""
    s.check_idle(row)
    if dist(row['q']) <= START_TOL:
        return row
    logs = [p for pattern in ('repeat-*.json', 'dry-stroke-*.json', 'series-*/*-trial-*.json')
            for base in (D, D.parent) for p in base.glob(pattern) if p.name.count('.') == 1]
    if logs:
        previous = json.loads(max(logs, key=lambda p: p.stat().st_mtime_ns).read_text())
        if previous['summary']['hardware'] and previous['summary']['stopped']:
            return preview(row, pos, previous['log'][-1]['goal'])
    raise RuntimeError('Нужна начальная поза ракетки или подтверждённая поза последнего взмаха')


class DrySeries:
    """Only the dry benchmark needs to rewind observations and return to Q."""

    def __init__(self, pos, start, series):
        self.pos = pos
        self.start = start['q']
        self.trials = iter(series)
        self.sources = {n: Replay(n) for n in series.distinct()}
        self.arm = Bridge()
        self.home = Return(self.start)
        self.active = None
        self.ack = None
        self.since = 0.
        self.rest = 0
        self.strokes = []
        self.recovery = []
        self.return_log = self.recovery
        self.cancelled = False

    def reset(self, x):
        # The executor calls reset once, immediately after acquiring the channel.
        self.active = None

    def next_stroke(self, x, t):
        trial = next(self.trials, None)
        if trial is None:
            return None
        self.arm.reset(x)
        self.active = self.arm
        self.source = self.sources[trial]
        self.source.i = 0
        self.since = t
        self.braking = None
        self.return_log = []
        self.strokes.append(dict(trial=trial, log=[], rtde=[], complete=False,
                                 after=self.return_log))
        return False  # first replay tick is in the stationary lead-in

    def return_home(self, x, expected, t):
        self.home.expected = expected
        self.home.reset(x)
        reason = self.home.g.path(x, feedback(Q, self.pos))
        if reason:
            raise RuntimeError(reason)
        self.active = self.home
        self.since = t
        self.rest = 0
        return True

    def control(self, r, t):
        if s.stopped():
            self.cancelled = True
            return None
        # A late acknowledgement must never consume the next observation.
        if self.ack is not None and r['ack'] != self.ack:
            return False
        x = feedback(r['q'], self.pos)
        if self.active is None:
            if dist(r['q'], self.start) > START_TOL:
                raise RuntimeError('Поза изменилась перед началом серии')
            if dist(self.start) > START_TOL:
                return self.return_home(x, self.start, t)
            return self.next_stroke(x, t)

        elapsed = t - self.since
        if self.active is self.home:
            if elapsed > 1.8:
                raise TimeoutError('Возврат не завершён')
            if self.home.n < RETURN_STEPS or self.rest < 25 or dist(r['q']) > START_TOL:
                return True
            if self.strokes:
                self.strokes[-1].update(complete=True, end_q=r['q'].tolist())
            return self.next_stroke(x, t)

        if elapsed > 1.4:
            raise TimeoutError('Взмах не завершён')
        if self.braking is None:
            packet = self.source(r, elapsed)
            if packet is not None:
                return packet
            if not self.source.complete or not self.arm.calls:
                raise RuntimeError('Неполная запись наблюдений')
            self.braking = t
            self.rest = 0
        if t - self.braking < .16 or np.any(self.arm.controller.v) or self.rest < 25:
            return 'brake'
        return self.return_home(x, self.arm.controller.x[:6], t)

    def observe(self, r):
        row = sample(r)
        # Same resting window as jog.executor. Noise extends the hold.
        self.rest = self.rest + 1 if row[1] < .001 and row[2] <= .001 else 0
        if self.active is self.arm:
            self.strokes[-1]['rtde'].append(row)

    def drive(self, *args, **kwargs):
        return self.active.drive(*args, **kwargs)

    @property
    def why(self):
        return self.active.why

    def report(self, r, x, goal, why):
        self.ack = r['ack'] + 1
        if self.active is self.arm:
            self.strokes[-1]['log'].append(decision(self.arm, r, goal, why))
        else:
            self.return_log.append([r['t'], r['speed'], r['q'].tolist(), goal.tolist(), self.ack])

    def save(self, directory, hardware, end, error):
        # All disk I/O is outside the servo loop.
        status = dict(hardware=hardware, stopped=end is not None, error=error,
                      completed=sum(a['complete'] for a in self.strokes),
                      steps=sum(len(a['log']) for a in self.strokes))
        (directory/'session.json').write_text(json.dumps(status, ensure_ascii=False))
        if self.recovery:
            (directory/'initial.before.json').write_text(json.dumps(self.recovery))
        with (directory/'series.jsonl').open('x') as f:
            for i, a in enumerate(self.strokes, 1):
                name = f"{i:03d}-trial-{a['trial']}"
                log, rtde = a['log'], a['rtde']
                summary = dict(hardware=hardware, decisions=log[-1]['index'] if log else 0,
                               steps=len(log), samples=len(rtde), peak=max((r[1] for r in rtde), default=0),
                               stopped=a['complete'] and end is not None)
                (directory/(name+'.json')).write_text(json.dumps(dict(summary=summary, log=log, rtde=rtde)))
                (directory/(name+'.after.json')).write_text(json.dumps(a['after']))
                print(json.dumps(dict(stroke=i, trial=a['trial'], hardware=hardware, log=name,
                                      complete=a['complete'], end_q=a.get('end_q'))), file=f)


def run_series(connect, pos, start, series, directory, hardware):
    initial_pose(start, pos)
    directory.mkdir()
    print('Журналы', directory, flush=True)
    runner = DrySeries(pos, start, series)
    end = error = None
    try:
        warmup(runner.arm, pos)
        end = run_controller(connect, pos, runner, runner.control, runner.report, runner.observe)
        if runner.cancelled:
            raise InterruptedError('STOP. Остановка подтверждена.')
        s.check(end)
        if len(runner.strokes) != series.count or not runner.strokes[-1]['complete']:
            raise RuntimeError('Серия завершилась досрочно')
    except BaseException as exc:
        error = str(exc) or type(exc).__name__
        raise
    finally:
        runner.arm.close()
        runner.home.close()
        runner.save(directory, hardware, end, error)
    print(f'Завершено {series.count}/{series.count}. Рука в исходной позе.')
    return end


def plan(pos, start, series):
    print(series.describe())
    for trial in series.distinct():
        print(f'Запись {trial}.', end=' ')
        s.precheck(pos, start, Replay(trial))


def main(argv=None):
    series, preview_only = parse(argv)
    if preview_only:
        print('Расчёт из номинальной позы без подключения к UR.')
        plan(175, dict(q=Q, v=np.zeros(6), running=False), series)
        return
    if not sys.stdin.isatty():
        raise RuntimeError('Требуется терминал оператора')
    for sig in [signal.SIGHUP, signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, s.interrupt)
    with s.exclusive():
        s.check_idle(s.still())
        pos, r = s.opening()
        start = initial_pose(r, pos)
        width = 1000 * s.gap(s.poses(feedback(r['q'], pos)))
        if not 0 < pos < 255 or not 5 < width < 55:
            raise RuntimeError('Проверить захват ракетки')
        print(f'Захват {width:.1f} мм.')
        if dist(r['q']) > START_TOL:
            print('Перед серией рука вернётся из конечной позы предыдущего взмаха.')
        plan(pos, start, series)
        print('Ракетка вне модели коллизий. Проверь фиксацию, ход ракетки и кабелей, отсутствие людей в зоне и доступ к аварийной остановке.')
        token = 'GO' if series.count == 1 else f'GO {series.count}'
        t = time.monotonic()
        if input(f'Введи {token} для запуска всей серии. Enter отменяет > ').strip() != token:
            print('Отмена')
            return
        if time.monotonic() - t > 60:
            raise RuntimeError('Подтверждение устарело')
        s.check_idle(s.still())
        pos2, r2 = s.opening()
        initial_pose(r2, pos2)
        if abs(pos2 - pos) > 2 or dist(r2['q'], r['q']) > START_TOL:
            raise RuntimeError('Изменилась поза или захват')
        run_series(s.connect, pos2, r2, series, D / ('series-' + uuid.uuid4().hex), True)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, EOFError, KeyboardInterrupt) as exc:
        sys.exit(f'Серия прервана. {exc or "Отменено оператором"}')
