"""Empty UR10e. Explicitly armed approach, Enter for one finite series."""

import json
import signal
import sys
import uuid
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path

import numpy as np
from jog.motion import LIMIT

from geometry import Q, here
from metrics import measure
from motion import approach, controller, period, speed, swings
from native import execute
from validate import preflight

HOME = np.array(
    [1.28998768, -1.66520085, 1.69343597, -1.59341588, -1.56306726, -0.31848413]
)


def show(name, report):
    st, own = report["gaps_mm"]
    print(
        f"{name}. TCP до {report['tcp']:.3f} м/с, зазоры стенд/звенья {st:.1f}/{own:.1f} мм."
    )


def check_start(q, pos):
    if not 0 <= pos <= 255:
        raise ValueError("Нет данных о положении губок")
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Нет углов руки")


def trial(n, guard, read, connect, ask, dest, stops=()):
    cap = guard.guard.tcp_limit
    pos, q = read()
    check_start(q, pos)
    go = approach(q)
    series = swings(n)
    print("Старт → цель, градусы")
    print(np.round(np.degrees(q), 1), "→", np.round(np.degrees(Q), 1))
    if go:
        show("Подвод", preflight(q, go, pos, guard, LIMIT))
    show(f"Серия из {n} взмахов", preflight(Q, series, pos, guard, cap))
    print(
        "Только пустой захват. Раскрытие сохраняется. Убери ракетку и мяч. Проверь весь ход, кабели, защиту зоны и аварийную остановку. Оставайся снаружи."
    )
    if go:
        if ask("GO для подвода, Enter отменяет > ").strip() != "GO":
            return
        pos2, q2 = read()
        if pos2 != pos or np.linalg.norm(q2 - q) > 0.002:
            raise RuntimeError("Положение изменилось после проверки")
        print("Подвод…")
        execute(connect, pos, q, go, LIMIT, dest / "approach.npy", guard, stops)
    print("Рука в стартовой позе. После взмахов вернётся в неё.")
    if ask(f"Enter запускает серию из {n} взмахов. Для отмены введи любой текст > "):
        return
    current, start = read()
    check_start(start, current)
    if max(abs(start - Q)) > 0.002:
        raise RuntimeError("Рука ушла из стартовой позы")
    report = preflight(start, series, current, guard, cap)
    rows = execute(
        connect, current, start, series, cap, dest / "series.npy", guard, stops
    )
    m = measure(rows)
    print(
        f"Рука остановилась. Проходов вверх {m['count']}/{n}. Пик TCP {m['peak_tcp']:.3f} м/с."
    )
    print("Скорость точки удара, м/с", np.round(m["hit_vz"], 3))
    print("Ход, мм", np.round(m["span_mm"], 1), "Интервалы, мс", np.round(m["t_ms"], 1))
    (dest / "report.json").write_text(
        json.dumps(dict(preflight=report, telemetry=m), indent=2)
    )
    if m["count"] != n:
        raise RuntimeError("По телеметрии не все взмахи достигли зоны удара")
    return m


def main():
    parser = ArgumentParser()
    parser.add_argument("--count", type=int, choices=[3, 4, 5], default=4)
    parser.add_argument("--move", action="store_true")
    args = parser.parse_args()
    print(f"30 см при e=0.78. Цель {speed:.3f} м/с, период {1000 * period:.1f} мс.")
    with closing(controller()) as guard:
        if not args.move:
            print("Расчёт в Lab от домашней позы. Нет подключения к руке.")
            show("Подвод", preflight(HOME, approach(HOME), 2, guard, LIMIT))
            show(
                "Взмахи",
                preflight(Q, swings(args.count), 2, guard, guard.guard.tcp_limit),
            )
            return
        if not sys.stdin.isatty():
            raise RuntimeError("Нужен интерактивный терминал")
        from jog.stand import connect, exclusive, opening

        def read():
            pos, r = opening()
            return pos, r["q"].copy()

        def cancel(sig, frame):
            raise InterruptedError("Сеанс прерван")

        for s in (signal.SIGHUP, signal.SIGTERM):
            signal.signal(s, cancel)
        home = Path.home()
        stops = tuple(
            d / "STOP"
            for d in [
                here,
                here.parent,
                here.parents[1],
                here.parents[2],
                home,
                home / "basketball",
                home / "chess-play",
                here.parent / "ping-bridge-1214",
                here.parent / "stand-vision-dQJTSbDl",
                here.parents[2] / "results/ceiling-d405",
                here.parents[2] / "results/exposure-d415",
            ]
        )
        if any(s.exists() for s in stops):
            raise InterruptedError("Установлен STOP")
        with exclusive():
            dest = here / ("empty-" + uuid.uuid4().hex)
            dest.mkdir()
            print("Журнал", dest)
            trial(args.count, guard, read, connect, input, dest, stops)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("Отмена. Перед входом в зону проверь остановку на пульте.")
    except (OSError, ValueError, RuntimeError) as err:
        sys.exit(f"Прервано. {err}. Проверь состояние руки на пульте.")
