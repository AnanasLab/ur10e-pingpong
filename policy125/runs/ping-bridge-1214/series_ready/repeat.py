"""Supervised dry strokes. Count selects series length, --trial pins one recording."""
import argparse
import json
import signal
import sys
import time
import uuid
from copy import copy
from dataclasses import dataclass

import numpy as np
from adapter import D, Q, Replay, Planner, feedback, vector, START_TOL
from execute import execute
from series_rtde import session
import stand as s


RETURN_STEPS = 100  # 0.8 s at 125 Hz
RETURN_ENVELOPE = 0.021  # rad, unchanged from the single-stroke implementation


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


def dist(a, b=Q):
    return np.max(abs(np.asarray(a) - b))


def inspect(r, expected):
    s.check_idle(r)
    if not np.isfinite(r['q']).all() or dist(r['q'], expected) > START_TOL:
        raise RuntimeError('Поза отличается от проверенной')
    if dist(r['q']) > RETURN_ENVELOPE:
        raise RuntimeError('За пределами траектории возврата')


def check_handoff(row, expected):
    if s.stopped():
        raise RuntimeError('STOP')
    if dist(row['q'], expected) > START_TOL:
        raise RuntimeError('Перед запуском изменилась поза')


class Return(Planner):
    def __init__(self, expected):
        super().__init__()
        self.expected = expected

    def reset(self, x):
        if dist(x[:6], self.expected) > START_TOL or dist(x[:6]) > RETURN_ENVELOPE:
            raise RuntimeError('Поза изменилась до возврата')
        super().reset(x)
        self.start = x.copy()
        self.n = 0

    def drive(self, x, dq, keys, *, deadline=None, publish=None):
        c = self.controller
        if dist(x[:6]) > RETURN_ENVELOPE or dist(x[:6], c.x[:6]) > .008:
            raise RuntimeError('Return tracking error')
        why = c.braking_path(x, vector(np.r_[dq, 0.]))
        if why:
            raise RuntimeError(why)
        p = copy(c)
        z = min(1., (self.n + 1) / RETURN_STEPS)
        target = self.start.copy()
        target[:6] += (Q - target[:6]) * z*z*(3-2*z)
        p.step(target, deadline=deadline)
        if p.why or abs(p.x[6] - self.start[6]) > 1e-10 or dist(p.x[:6]) > RETURN_ENVELOPE:
            raise RuntimeError(p.why or 'Return envelope')
        goal = self._checked_goal(x, p)
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('Return deadline')
        if publish is not None and not publish(goal, deadline=deadline):
            raise TimeoutError('RTDE deadline')
        c.commit(p.v, p.why)
        self.n += 1
        return goal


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


def index(connect, pos, path, start):
    p = Return(start['q'])
    rows = []
    last_seq = None

    def control(r, t):
        if s.stopped() or t > 1.8:
            raise RuntimeError('STOP or timeout')
        if p.n >= RETURN_STEPS and r['ack'] == last_seq:
            return None
        return True

    def report(r, x, g, why):
        nonlocal last_seq
        last_seq = r['ack'] + 1
        rows.append([r['t'], r['speed'], r['q'].tolist(), g.tolist()])

    try:
        end = session(connect, pos, control, report, planner=p,
                      handoff=lambda row: check_handoff(row, start['q']))
        s.check(end)
        return end
    finally:
        p.close()
        with path.open('x') as f:
            json.dump(rows, f)


def cycle(connect, pos, start, base, hardware, trial):
    s.check(start)
    source = Replay(trial)

    def guard(row, t):
        if s.stopped():
            raise RuntimeError('STOP')
        return source(row, t)

    out, end = execute(connect, pos, guard, base.with_suffix('.json'),
                       hardware=hardware, return_end=True,
                       handoff=lambda row: check_handoff(row, Q))
    if not out['stopped'] or not source.complete or s.stopped():
        raise RuntimeError('Incomplete stroke')
    # Check against the final target from this stroke, not an endpoint of another replay.
    preview(end, pos, end['last_goal'])
    if dist(end['q']) > START_TOL:
        end = index(connect, pos, base.with_suffix('.after.json'), end)
    return end


def initial_pose(row, pos):
    """Allow recovery from a previous confirmed dry stroke, including older logs."""
    s.check_idle(row)
    if dist(row['q']) <= START_TOL:
        return row
    logs = [p for pattern in ('repeat-*.json', 'dry-stroke-*.json', 'series-*/*-trial-*.json')
            for p in D.glob(pattern) if p.name.count('.') == 1]
    if logs:
        previous = json.loads(max(logs, key=lambda p: p.stat().st_mtime_ns).read_text())
        if previous['summary']['hardware'] and previous['summary']['stopped']:
            return preview(row, pos, previous['log'][-1]['goal'])
    raise RuntimeError('Нужна начальная поза ракетки или подтверждённая поза последнего взмаха')


def run_series(connect, pos, start, series, directory, hardware):
    directory.mkdir()
    print('Журналы', directory)
    state = start
    if dist(start['q']) > START_TOL:
        initial_pose(start, pos)
        state = index(connect, pos, directory / 'initial.before.json', start)
    with (directory / 'series.jsonl').open('x', buffering=1) as f:
        for i, trial in enumerate(series, 1):
            base = directory / f'{i:03d}-trial-{trial}'
            print(f'Взмах {i}/{series.count} по записи {trial}', flush=True)
            record = dict(stroke=i, trial=trial, hardware=hardware, log=base.name)
            try:
                state = cycle(connect, pos, state, base, hardware, trial)
                s.check(state)
            except BaseException as exc:
                print(json.dumps(dict(record, complete=False, error=str(exc))), file=f)
                raise
            print(json.dumps(dict(record, complete=True, end_q=state['q'].tolist())), file=f)
    print(f'Завершено {series.count}/{series.count}. Рука в исходной позе.')
    return state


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
    main()
