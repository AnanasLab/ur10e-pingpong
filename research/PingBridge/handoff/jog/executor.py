"""RTDE position stream. Only the operator UI can start a station session."""

import math, struct, time, socket
from contextlib import ExitStack
from pathlib import Path
from secrets import randbelow
import numpy as np
from .motion import DT, Planner, feedback, poses, OFFSET, LIMIT

HEADER = struct.Struct(">Hc")
OUT = struct.Struct(">B31diIIiid")
IN = struct.Struct(">Bii6d")
FIELDS = b"timestamp,actual_q,actual_qd,actual_TCP_pose,tcp_offset,actual_TCP_speed,robot_mode,robot_status_bits,safety_status_bits,output_int_register_24,output_int_register_25,output_double_register_24"
INPUT = b"input_int_register_24,input_int_register_25," + b",".join(
    f"input_double_register_{n}".encode() for n in range(24, 30)
)
PROGRAM = Path(__file__).with_name("position.script").read_bytes()
now = time.monotonic


class Link:
    def __init__(self, stack, connect):
        self.connect = connect
        self.stack = stack
        self.socket = s = stack.enter_context(connect(30004))
        self.f = stack.enter_context(s.makefile("rb"))
        if self.ask(b"V", b"\0\2") != b"\1":
            raise RuntimeError("Нет RTDE v2")
        self.version = struct.unpack(">4I", self.ask(b"v"))
        if self.version[:3] != (5, 22, 2):
            raise RuntimeError("Другая версия контроллера")
        r = self.ask(b"O", struct.pack(">d", 500.0) + FIELDS)
        if (
            not r[0]
            or r[1:]
            != b"DOUBLE" + b",VECTOR6D" * 5 + b",INT32,UINT32,UINT32,INT32,INT32,DOUBLE"
        ):
            raise RuntimeError(r)
        self.out = r[0]
        r = self.ask(b"I", INPUT)
        if not r[0] or r[1:] != b"INT32,INT32" + b",DOUBLE" * 6:
            raise RuntimeError("Регистры RTDE заняты")
        self.recipe = r[0]
        if self.ask(b"S") != b"\1":
            raise RuntimeError("Нет потока")
        s.settimeout(0.35)
        self.seq = randbelow(90000000) + 10000
        self.baseline = None

    def send(self, kind, payload, *, deadline=None):
        packet = HEADER.pack(3 + len(payload), kind) + payload
        if deadline is not None and now() >= deadline:
            return False
        self.socket.sendall(packet)
        return True

    def get(self):
        while True:
            n, k = HEADER.unpack(self.f.read(3))
            if n < 3:
                raise ValueError("RTDE header")
            data = self.f.read(n - 3)
            if k != b"M":
                return k, data
            if b"SafetySetup has not been confirmed" not in data:
                raise RuntimeError(data)

    def ask(self, k, body=b""):
        self.send(k, body)
        a, d = self.get()
        if a != k:
            raise RuntimeError(a)
        return d

    def sample(self):
        k, b = self.get()
        if k != b"U" or b[0] != self.out:
            raise RuntimeError("RTDE packet")
        a = OUT.unpack(b)
        tick = a[1]
        delay = now() - tick
        if self.baseline is None or delay < self.baseline:
            self.baseline = delay
        # URSim has a virtual clock that runs slower than wall time.
        # Check interarrival gaps there. On hardware also track buffered age.
        received = now()
        gap = received - getattr(self, "received", received)
        self.received = received
        if gap > 0.022 or (
            self.socket.family != socket.AF_UNIX and delay - self.baseline > 0.022
        ):
            raise TimeoutError("Запоздала телеметрия")
        if not all(map(math.isfinite, a)) or a[32] != 7 or not a[33] & 1 or a[34] != 1:
            raise RuntimeError(f"Режим UR {a[32]}, статус {a[34]}")
        return dict(
            t=tick,
            q=np.array(a[2:8]),
            v=np.array(a[8:14]),
            tcp=np.array(a[14:20]),
            offset=np.array(a[20:26]),
            speed=math.hypot(*a[26:29]),
            running=bool(a[33] & 2),
            ack=a[35],
            state=a[36],
            trip=a[37],
        )

    def publish(self, q=None, exit=False, *, deadline=None):
        if q is None:
            if not exit:
                raise ValueError("Нет цели")
            q = self.last_goal
        if not np.isfinite(q).all() or max(abs(q)) > 2 * np.pi:
            raise ValueError("Угол сустава")
        if hasattr(self, "last_goal") and np.linalg.norm(q - self.last_goal) > 0.0035:
            raise ValueError("Разрыв траектории")
        payload = IN.pack(self.recipe, self.seq, int(exit), *q)
        if not self.send(b"U", payload, deadline=deadline):
            return False
        self.last_goal = q.copy()
        return True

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


def check_tcp(row, x, sock):
    # Only the isolated simulation uses nominal UR kinematics over a Unix socket.
    tolerance = 0.015 if sock.family == socket.AF_UNIX else 0.002
    if (
        max(abs(row["offset"] - OFFSET)) > 0.0001
        or np.linalg.norm(row["tcp"][:3] - poses(x)["tcp"][:3, 3]) > tolerance
    ):
        raise RuntimeError("TCP не совпадает с калибровкой")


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
