"""Operator-only real stand panel over one SSH stdio channel."""

from threading import Thread, Event
from pathlib import Path
from collections import deque
from time import monotonic as now
import sys, struct, os, json, secrets
from sorbonne_control.readout import rtde
from .stand import exclusive, opening, connect
from .executor import session
from .motion import feedback, Planner, VALID, OFFSET, LIMIT, REF, RESERVE, SELF

sys.path.insert(0, str(Path.home() / "chess-play/current/live"))
from cameras import Feed, camera_service_idle
from camera_rig import NATIVE_SIZES
import cv2 as cv

cv.setNumThreads(1)


class Station:
    def __init__(self):
        self.stop = Event()
        self.arm = Event()
        self.measure = Event()
        self.view = 0
        self.raw = None
        self.pos = None
        self.problem = ""
        self.phase = "idle"
        self.key = (0.0, 0.0, [], 0, 0.0)
        self.epoch = 0
        self.feed = {}
        self.planner = Planner()

        self.speed = 0.0
        self.peak = 0.0
        self.why = ""
        self.video = 0.0
        self.kill = True
        self.last_frame = 0.0
        self.acked = 0
        self.awaiting = 0
        self.since = 0.0

    def listen(self):
        try:
            for line in sys.stdin.buffer:
                if len(line) > 600:
                    break
                msg = json.loads(line)
                k = msg["keys"]
                if not isinstance(k, list) or set(k) - VALID:
                    break
                t = now()
                echo = float(msg["stamp"])
                ack = msg.get("image", 0)
                if ack > self.acked and ack <= self.awaiting:
                    self.acked = ack
                    self.last_frame = t
                if msg["op"] == "stop":
                    self.kill = True
                    self.arm.clear()
                if not 0 <= t - echo < 0.32:
                    continue
                self.view = int(msg["view"])
                op = msg["op"]
                if op == "measure" and self.phase == "idle":
                    self.measure.set()
                if op == "arm" and not k and self.phase == "idle" and self.kill:
                    self.kill = False
                    self.arm.set()
                if msg["epoch"] != self.epoch or self.phase != "live":
                    k = []
                changed = (
                    t
                    if k != self.key[2] or msg["epoch"] != self.key[3]
                    else self.key[4]
                )
                self.key = (t, echo, k, msg["epoch"], changed)
        except Exception as e:
            print(str(e), file=sys.stderr)
        finally:
            self.kill = True
            self.stop.set()

    def observe(self):
        while not self.stop.is_set():
            try:
                with rtde() as f:
                    while not self.stop.is_set():
                        sample = f.read()
                        self.raw = sample
                        if not sample["normal"]:
                            self.pos = None
                            self.kill = True
                        if self.phase == "idle" and sample["running"]:
                            self.pos = None
            except Exception:
                self.kill = True
                self.raw = None
                self.pos = None
                self.stop.wait(1.0)

    def video_loop(self):
        try:
            s = Path(f"/run/user/{os.getuid()}/sorbonne-camera.sock")
            if s.exists() and not camera_service_idle():
                raise RuntimeError("Камеры заняты")
            for view, i in enumerate((3, 1, 0, 2)):
                self.feed[view] = Feed(i, NATIVE_SIZES[i], 15)
            self.stop.wait()
        except Exception as exc:
            self.problem = str(exc)
        finally:
            for f in self.feed.values():
                f.close()

    def lease(self):
        t = now()
        arrival, echo = self.key[:2]
        if (
            self.stop.is_set()
            or self.kill
            or t - arrival > 0.16
            or t - echo > 0.32
            or t - self.video > 0.40
            or t - self.last_frame > 0.42
        ):
            return False
        return True

    def run_control(self):
        while not self.stop.is_set():
            probe = self.measure.is_set()
            if not probe and not self.arm.is_set():
                self.stop.wait(0.03)
                continue
            self.phase = "probe"
            self.problem = self.why = ""
            self.measure.clear()
            self.arm.clear()
            try:
                if not probe and not self.lease():
                    raise RuntimeError("Нет свежих кадров или связи")
                with exclusive():
                    pos, row = opening()
                    self.pos = pos

                    if probe:
                        continue
                    if not self.lease():
                        raise RuntimeError("Запуск отменён")
                    p = Planner()
                    try:
                        x = feedback(row["q"], pos)
                        reason = p.g.path(x, x)
                        if reason:
                            raise RuntimeError("Граница · " + reason)
                        self.phase = "start"
                        self.peak = 0.0
                        self.epoch = secrets.randbelow(100000000) + 1
                        last = now()
                        log = deque(maxlen=75000)

                        def keys(r, t):
                            nonlocal last
                            if not self.lease():
                                return None
                            if self.phase == "start":
                                self.phase = "live"
                            _, _, k, e, changed = self.key
                            if e != self.epoch:
                                k = []
                            r["keys"] = k
                            r["key_since"] = changed
                            r["begin"] = now()
                            if k:
                                last = now()
                            if now() - last > 45 or t > 540:
                                return None
                            return k

                        trace = bytearray()

                        def observe(r):
                            r["received"] = now()
                            self.speed = r["speed"]
                            self.peak = max(self.peak, self.speed, r["trip"])
                            trace.extend(
                                struct.pack(
                                    "<8d",
                                    r["t"],
                                    r["speed"],
                                    r["trip"],
                                    max(abs(r["v"])),
                                    *r["tcp"][:3],
                                    r["received"],
                                )
                            )

                        def report(r, x, goal, why):
                            self.why = why
                            log.append(
                                json.dumps(
                                    dict(
                                        t=r["t"],
                                        keys=r["keys"],
                                        key_since=r["key_since"],
                                        received=r["received"],
                                        begin=r["begin"],
                                        sent=now(),
                                        seq=r["ack"] + 1,
                                        q=r["q"].tolist(),
                                        dq=r["v"].tolist(),
                                        tcp=r["tcp"].tolist(),
                                        speed=r["speed"],
                                        q_ref=goal.tolist(),
                                        pos=pos,
                                        motion_blocked=p.controller.blocked,
                                        reason=why,
                                    )
                                )
                                + "\n"
                            )

                        try:
                            session(
                                connect, pos, keys, report, planner=p, observe=observe
                            )
                        finally:
                            self.phase = "closing"
                            self.kill = True
                            if log:
                                out = Path("checks") / (
                                    "jog-session-" + str(self.epoch) + ".jsonl"
                                )
                                out.with_suffix(".rtde.f64").write_bytes(trace)
                                with out.open("x") as fp:
                                    fp.writelines(log)
                    finally:
                        p.close()
            except Exception as exc:
                self.problem = str(exc)[:100]
                print(repr(exc), file=sys.stderr, flush=True)
            finally:
                self.kill = True
                self.speed = 0.0
                self.epoch = 0
                self.phase = "idle"

    def snapshot(self):
        r = self.raw
        good = r is not None and now() - r["received_s"] < 0.05
        ready = (
            good
            and r["normal"]
            and r["safety_bits"] == 1
            and max(abs(r["offset"] - OFFSET)) <= 0.0001
        )
        note = self.problem or (
            "Такт просрочен" if self.why == "deadline" else self.why
        )
        info = None
        if not good:
            note = "Нет свежей телеметрии"
        elif r["mode"] == 3:
            note = "Приводы выключены"
        elif not ready:
            note = "Проверьте режим UR и TCP"
        elif self.phase == "idle" and r["running"]:
            note = "UR занят другой программой"
        elif self.pos is not None:
            info = self.planner.measure(feedback(r["q"], self.pos))
        elif not note:
            note = "Считайте положение захвата"
        still = bool(ready and not r["running"] and max(abs(r["v"])) < 0.001)
        view = self.view
        f = self.feed.get(view)
        frame = f.frame if f else None
        img = b""
        if frame is not None and now() - frame[0] < 0.35:
            self.video = frame[0]
            if self.acked == self.awaiting or now() - self.since > 0.36:
                bgr = frame[1]
                if f.i in (0, 1):
                    bgr = bgr[::-1, ::-1]
                im = cv.resize(
                    bgr,
                    (800, round(800 * bgr.shape[0] / bgr.shape[1])),
                    interpolation=cv.INTER_AREA,
                )
                img = cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 72])[
                    1
                ].tobytes()
                self.awaiting += 1
                self.since = now()
        else:
            self.video = 0.0
            if self.phase == "live":
                self.kill = True
        payload = dict(
            phase=self.phase,
            limits=[LIMIT * 1000, REF * 1000, RESERVE * 1000, SELF * 1000],
            epoch=self.epoch,
            stamp=now(),
            ready=still,
            video=bool(self.video),
            image=self.awaiting,
            view=view,
            speed=self.speed * 1000,
            peak=self.peak * 1000,
            note=note,
            info=info,
        )
        raw = json.dumps(payload, allow_nan=False).encode()
        sys.stdout.buffer.write(struct.pack(">II", len(raw), len(img)) + raw + img)
        sys.stdout.buffer.flush()

    def run(self):
        video = Thread(target=self.video_loop, daemon=True)
        video.start()
        for fn in (self.listen, self.observe):
            Thread(target=fn, daemon=True).start()
        driver = Thread(target=self.run_control)
        driver.start()
        try:
            while not self.stop.is_set():
                self.snapshot()
                self.stop.wait(0.065)
        finally:
            self.stop.set()
            self.kill = True
            driver.join(timeout=6)
            video.join(timeout=12)
            self.planner.close()


if __name__ == "__main__":
    os.umask(0o077)
    Station().run()
