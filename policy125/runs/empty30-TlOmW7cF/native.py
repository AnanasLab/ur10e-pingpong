"""Finite joint path, UR watchdog and supervised RTDE. No hardware connections on import."""

import gc
import socket
from contextlib import ExitStack, contextmanager
from time import monotonic

import numpy as np
from jog.executor import Link, check_tcp
from jog.motion import OFFSET, feedback
from sorbonne_control import control as c

from motion import trace


@contextmanager
def realtime():
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


def program(seq, start, moves, cap):
    lines = []
    for move in moves:
        lines.append(
            "    movej("
            + str(move.to.tolist())
            + ",a=%.10f,v=%.10f,r=0)" % (move.a, move.v)
        )
    return f"""def empty_test():
  local done = False
  thread flight():
{chr(10).join(lines)}
    done = True
    sync()
  end
  local reason = 0
  local beat = read_input_integer_register(24)
  local age = 0
  rtde_set_watchdog("input_int_register_24",20.0,"stop")
  write_output_integer_register(24,{seq})
  write_output_integer_register(25,1)
  if beat != {seq} or read_input_integer_register(25) != 0 or norm(get_actual_joint_positions()-{start.tolist()}) > 0.002:
    write_output_integer_register(25,4)
  else:
    local worker = run flight()
    while not done and reason == 0:
      local vel = get_actual_tcp_speed()
      local joints = get_actual_joint_speeds()
      local ix = 0
      if norm([vel[0],vel[1],vel[2]]) > {cap}:
        reason = 5
      end
      while ix < 6:
        if norm(joints[ix]) > {float(c.SPEED[0])}:
          reason = 6
        end
        ix = ix+1
      end
      if read_input_integer_register(25) != 0:
        reason = 7
      end
      local n = read_input_integer_register(24)
      if n == beat:
        age = age+1
        if age >= 12:
          reason = 3
        end
      else:
        age = 0
        beat = n
      end
      sync()
    end
    if reason != 0:
      kill worker
      stopj({float(c.BRAKE[0])})
    else:
      join worker
      reason = 2
    end
    write_output_integer_register(25,reason)
  end
end
""".encode("ascii")


def simulate(folder):
    def unix(port):
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(2)
        s.connect(str(folder / str(port)))
        return s

    return unix


def execute(connect, pos, start, moves, cap, dest, guard, stops=()):
    rows = []
    budget = 3 + 2 * 0.002 * len(trace(start, moves))
    with realtime(), ExitStack() as stack:
        link = Link(stack, connect)
        for _ in range(50):
            r = link.sample()
            if r["running"] or max(abs(r["v"])) > 0.001:
                raise RuntimeError("UR не в покое")
        check_tcp(r, feedback(r["q"], pos), link.socket)
        if np.linalg.norm(r["q"] - start) > 0.002:
            raise RuntimeError("Стартовая поза изменилась")
        token = link.seq
        cmd = program(token, start, moves, cap)
        deadline = monotonic() + budget
        running = False
        last = r
        if any(s.exists() for s in stops):
            raise InterruptedError("STOP")
        tx = stack.enter_context(connect(30002))
        stopped = False
        link.publish(start)
        try:
            tx.sendall(cmd)
            while True:
                r = link.sample()
                rows.append(
                    [
                        r["t"],
                        *r["q"],
                        *r["v"],
                        r["speed"],
                        r["state"],
                        r["ack"],
                        int(r["running"]),
                    ]
                )
                if monotonic() > deadline or any(s.exists() for s in stops):
                    raise InterruptedError("STOP или истекло время программы")
                if r["t"] - last["t"] > 0.012:
                    raise TimeoutError("Пропуск RTDE")
                x = feedback(r["q"], pos)
                err = guard.guard.path(
                    feedback(last["q"], pos), x
                ) or guard.braking_path(x, np.r_[r["v"], 0.0])
                if err:
                    raise RuntimeError(err)
                if r["speed"] > cap or np.any(abs(r["v"]) > c.SPEED[:6]):
                    raise RuntimeError("Превышение скорости")
                if np.max(abs(r["offset"] - OFFSET)) > 0.0001:
                    raise RuntimeError("TCP изменён")
                last = r
                if r["ack"] == token:
                    if not r["running"]:
                        stopped = True
                        if r["state"] != 2:
                            raise RuntimeError("Остановка UR, код " + str(r["state"]))
                        break
                    running = True
                    link.seq += 1
                elif running:
                    raise RuntimeError("Потеря управления")
                link.publish(start)
            for _ in range(50):
                r = link.sample()
                if r["running"]:
                    raise RuntimeError("Программа запущена извне")
            if max(abs(r["v"])) > 0.001 or max(abs(r["q"] - moves[-1].to)) > 0.002:
                raise RuntimeError("UR не подтвердил остановку в конечной позе")
            pause(link)
            return np.array(rows)
        finally:
            try:
                if not stopped:
                    # Keep the heartbeat alive while UR decelerates after cancellation.
                    end = monotonic() + 1.0
                    link.publish(exit=True)
                    while monotonic() < end:
                        row = link.sample()
                        if row["ack"] == token and not row["running"]:
                            pause(link)
                            break
                        link.seq += 1
                        link.publish(exit=True)
            finally:
                np.save(dest, np.array(rows))


def pause(link):
    # Pause the RTDE output stream before closing its socket.
    link.send(b"P", b"")
    kind, b = link.get()
    while kind == b"U":
        kind, b = link.get()
    if kind != b"P" or b != bytes([1]):
        raise RuntimeError("UR не подтвердил закрытие RTDE")
