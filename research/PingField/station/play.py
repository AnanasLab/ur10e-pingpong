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


def play(connect, pos, camera, destination, *, hardware, start, profile=80):
    arm = Bridge(calibrated=True, profile=profile)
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
        summary = dict(profile=profile, hardware=hardware, stopped=end is not None, error=error, pos=pos,
                       end_q=None if end is None else end['q'].tolist(), setup_steps=len(setup_log),
                       reason=camera.ball.reason, decisions=arm.calls, flights=camera.ball.flight,
                       steps=len(log), peak=max((r[1] for r in telemetry), default=0.))
        with destination.open('x') as f:
            json.dump(dict(summary=summary, log=log, rtde=telemetry, setup=setup_log), f, ensure_ascii=False)
        if end is None:
            print('Подтверждения остановки от UR нет. Проверь состояние на пульте.')
    print(f"Рука остановлена. {camera.ball.reason}. Дуг по камерам {camera.ball.flight}, решений {arm.calls}.")
    return summary


def check_camera(root):
    until = time.monotonic() + 2.
    while time.monotonic() < until:
        if (root/'finished').exists():
            break
        path = root/'packet.json'
        if path.is_file() and 0 <= time.monotonic() - json.loads(path.read_bytes())['time'] <= .045:
            return
        time.sleep(.01)
    raise RuntimeError('Нет свежих данных трёх камер')


def grip():
    pos, r = stand.opening()
    stand.check_idle(r)
    width = 1000 * stand.gap(stand.poses(stand.feedback(r['q'], pos)))
    if not (0 < pos < 255 and 5 < width < 55):
        raise RuntimeError('Проверить захват ракетки')
    return pos, r['q']


def prepare(root, pos, q):
    if dist(q) <= START_TOL:
        return
    last = max(root.parent.glob('vision.*/motion.json'), key=lambda p: p.stat().st_mtime_ns, default=None)
    saved = json.loads(last.read_bytes())['summary'] if last else {}
    if (not saved.get('hardware') or not saved.get('stopped') or saved.get('error')
            or saved.get('reason') == 'STOP' or abs(saved['pos'] - pos) > 2
            or dist(q, np.asarray(saved['end_q'])) > START_TOL):
        raise RuntimeError('Поза отличается от старта и последней подтверждённой остановки')
    preview_home(q, pos)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--profile', type=int, choices=(80,90), default=80)
    args = parser.parse_args()
    root = args.directory.resolve()
    if not sys.stdin.isatty() or root.parent != Path(__file__).resolve().parent or not root.name.startswith('vision.'):
        raise RuntimeError('Нужны терминал и новая сессия камер')
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stand.interrupt)
    with stand.exclusive():
        check_camera(root)
        pos, q = grip()
        prepare(root, pos, q)
        if dist(q) > START_TOL:
            print(f'После GO сначала возврат из предыдущей попытки, до {np.degrees(dist(q)):.1f}° по суставу.')
        if args.profile == 90:
            print('Экспериментальный профиль. Цель TCP до 90 мм/с, ускорение суставов до 6 рад/с². На руке не проверен.')
        print('3 камеры. Одна подача, до 5 с после первого отскока. Без автовозврата.')
        print('Проверь крепление, кабели, защиту, свободную зону руки и ракетки, доступ к остановке. Ракетка вне модели коллизий.')
        before = time.monotonic()
        if input('GO для запуска, Enter отменяет > ').strip() != 'GO':
            print('Отмена')
            return
        if time.monotonic() - before > 60:
            raise RuntimeError('Подтверждение устарело')
        pos2, q2 = grip()
        if abs(pos2 - pos) > 2 or max(abs(q - q2)) > START_TOL:
            raise RuntimeError('Изменилась поза или захват')
        if (dist(q) > START_TOL) != (dist(q2) > START_TOL):
            raise RuntimeError('Изменился стартовый маршрут')
        prepare(root, pos2, q2)
        check_camera(root)
        if (root/'armed.json').exists() or (root/'finished').exists():
            raise RuntimeError('Сессия камер уже использована')
        play(stand.connect, pos2, LiveBall(root, pos2), root/'motion.json', hardware=True, start=q2, profile=args.profile)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, EOFError, KeyboardInterrupt) as exc:
        sys.exit(f'Попытка прервана. {exc or "Отмена"}')
