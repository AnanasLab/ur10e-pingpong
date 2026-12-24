"""Sorbonne Lab CPU simulation workers. No hardware interface."""

import os
import traceback

import cv2 as cv
import numpy as np
from channel import Channel
from design import release, schedules
from flights import Task, issue, read, tool, wrap
from rig import NAMES, P, cameras, configure
from sensor import render_on

from experiment import lens, resize
from tracker import Tracker

WINDOWS = ((92, 0, 240), (64, 0, 320), (266, 0, 320))
SIZES = ((424, 240), (640, 480), (640, 480))


class Scene:
    def __init__(self, index, room):
        configure()
        self.index = index
        self.task = t = Task(False, width=0.0285, d=25)
        wrap(t)
        self.env = t.e
        t.e.capture_enabled = False
        self.tracker = Tracker(blocks=True)
        self.frames = np.memmap("crops.bin", dtype=np.uint8, mode="r+", shape=(32, 3, 320, 320, 3))[
            index
        ]
        self.room = room
        if room == "gray":
            import gray_scene

            gray_scene.attach(t, NAMES, render_on)
        elif room:
            render_on(t, NAMES)

    def start(self, mode):
        self.mode = mode
        self.step_n = 0
        self.seq = self.index
        self.reset()
        self.detections = 0
        self.forecasts = 0
        self.hits = 0
        self.resets = 0
        self.shots = 0
        self.blocks = 0
        return self.features()

    def reset(self):
        row = release(self.seq)
        self.rng = np.random.default_rng([874, self.seq])
        self.loft = os.getenv("PING_LOFT") in ("1", "low")
        if self.loft:
            row[6] = (
                self.rng.uniform(0.30, 0.50)
                if os.getenv("PING_LOFT") == "1"
                else self.rng.uniform(0.09, 0.12)
            )
        self.task.touch.clear()
        self.obs = self.task.reset(row[4:7], row[7:13])
        self.tracker.reset()
        _, c, _, _ = schedules(self.seq, "random")
        self.queue = Channel(c)
        self.base = np.array([70.0, 67.3, 80.5]) + self.rng.uniform(-15, 15, 3)
        self.cmd = self.obs["q"]
        self.inc = np.zeros(5)
        self.lead = np.zeros(2)
        self.tilt = np.zeros(2)
        self.seq += 32
        self.tt = 0
        self.last = None

    def features(self):
        c = self.env.controller
        b = np.zeros(15)
        guess = self.tracker.forecast(self.tt * 0.008) if self.mode in ("proxy", "rgb") else None
        self.lead = np.zeros(2)
        self.tilt = np.zeros(2)
        if guess:
            self.forecasts += 1
            x, v = guess["position"], guess["velocity"]
            dest = guess["return_xy"]
            delta = guess["return_time"] - self.tt * 0.008
            b = np.r_[
                x * 4,
                v / 3,
                dest * 8,
                delta,
                guess["age"] * 5,
                np.sqrt(np.diag(guess["covariance"])[:3]) * 100,
                guess["counts"].sum() / 60,
                1.0,
            ]
            self.lead = np.clip(5 * (dest - (tool(c) - P)[:2]), -0.12, 0.12)
            self.tilt = np.clip(-0.35 * dest - 0.16 * v[:2], -0.06, 0.06)
        phi = self.tt * np.pi / 16
        return np.r_[
            b,
            (tool(c) - P) * 8,
            -c.frames["tool0"][:3, 1],
            self.obs["dq"],
            self.inc,
            np.sin(phi),
            np.cos(phi),
        ].astype("f")

    def prepare(self):
        e = self.env
        self.shots += 1
        links = e.controller.frames
        self.poses = cameras(links)
        if self.room:
            images = e.scene.capture(links, e.scene.truth["objects"])
            for j, name in enumerate(NAMES):
                x, y, w = WINDOWS[j]
                im = resize(images[name], j, SIZES[j])[y : y + w, x : x + w]
                self.frames[j, :w, :w] = im[:, :, ::-1]
        else:
            ball, _ = read(e, "ball")
            d = []
            for j, name in enumerate(NAMES):
                T = self.poses[name]
                X = (ball - T[:3, 3]) @ T[:3, :3]
                K, D = lens(j, SIZES[j])
                uv = cv.projectPoints(X.reshape(1, 3), np.zeros(3), np.zeros(3), K, D)[0].ravel()
                x, y, w = WINDOWS[j]
                margin = K[0, 0] * 0.02 / max(0.05, X[2]) + 1.5
                ok = (
                    X[2] > 0.04
                    and min(uv[0] - x, uv[1] - y, w - uv[0] + x, w - uv[1] + y) > margin
                    and self.rng.random() > 0.025
                )
                z = uv + self.tracker.calib[0][j] + self.rng.normal(0, [0.21, 0.30])
                d.append([*z, float(ok)])
            self.ingest(d)

    def ingest(self, det):
        t = self.tt * 0.008
        for j, (u, v, score) in enumerate(det):
            if score < 0.25:
                continue
            name = NAMES[j]
            box = dict(camera=name, exposure_s=t, u=u, v=v, confidence=score, touches_edge=False)
            arrival = t + 0.001 * (self.base[j] + self.rng.uniform(-25, 25) + 9.46558)
            self.detections += int(self.tracker.add(box, arrival, self.poses[name]))

    def step(self, act, conn):
        inc = np.tanh(act)
        reward = -0.002 * np.sum((inc - self.inc) ** 2)
        self.inc = inc
        for _ in range(2):
            c = self.env.controller
            prev = len(self.task.touch)
            cmd = issue(
                c,
                self.obs,
                self.tt + 1,
                1.45 + 0.16 * inc[2],
                self.tilt + 0.025 * inc[3:],
                self.lead + 0.04 * inc[:2],
            )
            self.queue.put(8 * self.tt, cmd)
            delivered = self.queue.sample(8 * self.tt)
            if delivered is not None:
                self.cmd = delivered[1]
            self.obs = self.env.step(self.cmd, 0.0285)
            self.tt += 1
            self.blocks += int(self.env.blocked)
            if len(self.task.touch) > prev:
                self.hits += 1
                self.tracker.reset(self.task.touch[-1][0])
                self.last = None
                x, _ = read(self.env, "ball")
                reward += 1 + np.exp(-np.sum((x[:2] - self.task.face()[0][:2]) ** 2) / 0.00125)
        x, _ = read(self.env, "ball")
        done = x[2] < P[2] - 0.065 or self.tt >= 1250
        if self.loft and len(self.task.touch) > 1:
            done = done or (self.task.touch[-1][0] - self.task.touch[-2][0] < 0.20)
        if done:
            reward -= 1
            self.resets += 1
            self.reset()
        capture = (self.step_n + 1) * 24 // 25 > self.step_n * 24 // 25
        self.step_n += 1
        if capture and self.mode != "physics":
            self.prepare()
            if self.mode == "rgb":
                conn.send(1)
                self.ingest(conn.recv())
        state = self.features()
        return state, reward, done


def run(index, room, conn):
    try:
        cv.setNumThreads(1)
        s = Scene(index, room)
        conn.send("ready")
        while True:
            op = conn.recv()
            if op is None:
                break
            if isinstance(op, str):
                if op == "stats":
                    conn.send(
                        np.array([s.shots, s.detections, s.forecasts, s.hits, s.resets, s.blocks])
                    )
                else:
                    conn.send(s.start(op))
            else:
                conn.send(s.step(op, conn))
        s.task.close()
    except BaseException:
        traceback.print_exc()
        conn.close()
        raise
