"""PingBridge series handoff, based on Sorbonne jog.executor 38a371b42d8a.
All sockets, commands, safety limits, sampling and checks use the shared executor.
"""
from contextlib import ExitStack
from time import monotonic as now
from jog.executor import Link as BaseLink, PROGRAM, check_tcp
from jog.motion import DT, Planner, feedback, OFFSET, LIMIT


class Link(BaseLink):
    def _idle(self, count, handoff=None):
        # Never restart URScript. Only a speed transient during preflight of
        # a supervised series may restart the consecutive sample count.
        last = None
        stable = 0
        until = now() + 1.0
        while stable < count:
            r = self.sample()
            if r["running"]:
                raise RuntimeError("На UR уже выполняется программа")
            if last is not None and not 0 < r["t"] - last <= 0.01:
                raise TimeoutError("Пропуск RTDE")
            last = r["t"]
            if handoff is not None:
                handoff(r)
            speed = max(abs(r["v"]))
            if speed > 0.001:
                if handoff is None:
                    raise RuntimeError(f"Скорость сустава до пуска {speed:.6g} рад/с")
                stable = 0
            else:
                stable += 1
            if handoff is not None and now() >= until:
                raise TimeoutError(f"Нет устойчивого покоя перед пуском, скорость {speed:.6g} рад/с")
        return r

    def begin(self, pos, *, handoff=None):
        r = self._idle(50, handoff)
        check_tcp(r, feedback(r["q"], pos), self.socket)
        self.publish(r["q"])
        tx = self.stack.enter_context(self.connect(30002))
        self._idle(6, handoff)
        tx.sendall(PROGRAM)
        until = now() + 3
        while now() < until:
            r = self.sample()
            if r["running"] and r["state"] == 1 and r["ack"] == self.seq:
                return r
        raise TimeoutError("UR не подтвердил запуск")


def session(connect, pos, control, report, *, planner=None, observe=None, handoff=None):
    """control(row, age) returns held keys or None for a latched stop."""
    with ExitStack() as stack:
        p = planner or Planner()
        if planner is None:
            stack.callback(p.close)
        link = Link(stack, connect)
        r = link.begin(pos) if handoff is None else link.begin(pos, handoff=handoff)
        p.reset(feedback(r["q"], pos))
        t0 = due = last = r["t"]
        lastsent = t0
        closing = False
        failure = ""
        try:
            while True:
                deadline = now() + DT
                t = r["t"]
                if observe:
                    observe(r)
                code = r["state"]
                if code == 5 or r["speed"] >= LIMIT - 0.003:
                    failure = "Лимит скорости TCP"
                elif not failure:
                    if code == 3:
                        failure = "Таймаут команд UR"
                    elif code == 4:
                        failure = "Разрыв потока команд"
                    elif t - last > 0.012 or t < last:
                        failure = "Пропуск RTDE"
                    elif max(abs(r["v"])) > 0.21:
                        failure = "Скорость сустава"
                    elif max(abs(r["offset"] - OFFSET)) > 0.0001:
                        failure = "Изменился TCP"
                if not r["running"]:
                    if not closing:
                        closing = True
                        failure = failure or "Программа завершена извне"
                        until = t + 1.0
                    # The program bit clears before encoder noise settles.
                    # Require 50 ms of observed rest before releasing ownership.
                    stable = 0
                    while stable < 25 and r["t"] < until:
                        r = link.sample()
                        if observe:
                            observe(r)
                        if r["running"]:
                            raise RuntimeError("Контроллер занят")
                        if max(abs(r["v"])) <= 0.001 and r["speed"] < 0.001:
                            stable += 1
                        else:
                            stable = 0
                    if stable < 25:
                        raise RuntimeError("Нет подтверждения остановки")
                    if failure:
                        raise RuntimeError(failure)
                    if code != 2:
                        raise RuntimeError("Внештатная остановка")
                    return r
                x = feedback(r["q"], pos)
                last = t
                if not closing and (failure or t >= due - 1.0e-6):
                    keys = control(r, t - t0)
                    if failure or keys is None:
                        link.publish(exit=True)
                        closing = True
                        until = t + 1
                    elif r["ack"] == link.seq:
                        check_tcp(r, x, link.socket)
                        link.seq += 1
                        goal = p.drive(
                            x, r["v"], keys, deadline=deadline, publish=link.publish
                        )
                        lastsent = t
                        due = t + DT
                        report(r, x, goal, p.why)
                    elif t - lastsent > 0.24:
                        raise TimeoutError("Нет подтверждения UR")
                if closing and t > until:
                    raise TimeoutError("Нет подтверждения остановки")
                r = link.sample()
        finally:
            if not closing:
                try:
                    link.publish(exit=True)
                except OSError:
                    pass
