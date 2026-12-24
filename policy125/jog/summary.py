"""Offline timing from a completed operator session. No network or robot access."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from sorbonne.model import fk
from .motion import Planner, feedback


def stats(v):
    return (
        dict(zip(("median", "p99", "max"), np.percentile(v, [50, 99, 100]).tolist()))
        if len(v)
        else None
    )


def analyze(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    trace = np.fromfile(path.with_suffix(".rtde.f64"), dtype="<f8").reshape(-1, 8)
    ur, speed, trip, joint_speed = trace[:, :4].T
    xyz = trace[:, 4:7] * 1000
    pc = trace[:, 7]
    t, recv, sent, changed = (
        np.array([r[k] for r in rows]) for k in ("t", "received", "sent", "key_since")
    )
    if not (
        np.all(np.diff(ur) > 0) and np.all(np.diff(pc) > 0) and np.all(np.diff(t) > 0)
    ):
        raise ValueError("Non-monotonic telemetry")
    q, ref = (np.array([r[k] for r in rows]) for k in ("q", "q_ref"))

    # Compare positions in the same kinematic model at the packet used for control.
    def tcp(angles):
        return (
            np.vstack(
                [
                    fk(a, 0)["tcp"][:, :3, 3]
                    for a in np.array_split(angles, (len(angles) + 999) // 1000)
                ]
            )
            * 1000
        )

    reference, measured = tcp(ref), tcp(q)
    distance = np.linalg.norm(reference - measured, axis=1)
    p = Planner()
    try:
        clearance = (
            np.array([p.g.inspect(feedback(row["q"], row["pos"]), 0.1) for row in rows])
            * 1000
        )
        closest = int(np.argmin(clearance[:, 0]))
        near = p.measure(feedback(q[closest], rows[closest]["pos"]))["stand"]
    finally:
        p.close()

    def rate(tm):
        return float((len(tm) - 1) / (tm[-1] - tm[0])) if len(tm) > 1 else None

    quiet = (speed < 0.001) & (joint_speed <= 0.001)
    # Command logs end before the final RTDE observations. Other programs may
    # take control during that tail, so keep it separate from keyboard events.
    last = int(np.searchsorted(ur, t[-1]))
    if last == len(ur) or abs(ur[last] - t[-1]) > 1e-6:
        raise ValueError("Last command is missing from RTDE data")
    tail = dict(
        samples_after_last_command=len(ur) - last - 1,
        duration_ms=float((ur[-1] - ur[last]) * 1000),
        peak_mm_s=float(speed[last:].max() * 1000),
        displacement_mm=float(np.linalg.norm(xyz[-1] - xyz[last])),
        max_distance_mm=float(np.linalg.norm(xyz[last:] - xyz[last], axis=1).max()),
    )
    actions = []
    active = np.array([bool(set(r["keys"]) - {"shift"}) for r in rows])
    for i in np.flatnonzero(active & ~np.r_[False, active[:-1]]):
        j = i + 1
        while j < len(rows) and active[j]:
            j += 1
        start = int(np.searchsorted(pc, changed[i]))
        keys = list(dict.fromkeys("+".join(r["keys"]) for r in rows[i:j]))
        event = dict(
            keys=keys,
            tick=int(i),
            blocked_ticks=sum(r["motion_blocked"] for r in rows[i:j]),
        )
        actions.append(event)
        if j >= len(rows):
            event["end"] = "session"
            continue
        next_press = np.flatnonzero(active[j:])
        last_tick = j + next_press[0] - 1 if len(next_press) else len(rows) - 1
        end = (
            np.searchsorted(pc, changed[j + next_press[0]])
            if len(next_press)
            else last + 1
        )
        off = int(np.searchsorted(pc, changed[j]))
        if off >= end or off == start:
            event["end"] = "insufficient data"
            continue
        event.update(
            held_ms=(changed[j] - changed[i]) * 1000,
            speed_at_release_mm_s=speed[off] * 1000,
            peak_mm_s=float(speed[start:end].max() * 1000),
            release_to_publish_ms=(sent[j] - changed[j]) * 1000,
        )
        moving = np.flatnonzero(~quiet[start:off])
        if not len(moving):
            event["end"] = "no measured motion before release"
            continue
        if start >= 25 and quiet[start - 25 : start].all():
            event["press_to_motion_ms"] = float(
                (pc[start + moving[0]] - changed[i]) * 1000
            )
        # Record the excursion until the next key even if feedback has
        # not yet been stationary for 25 consecutive samples.
        event["max_before_next_event_mm"] = float(
            np.linalg.norm(xyz[off:end] - xyz[off], axis=1).max()
        )
        # Anchor the two reference positions to the UR TCP at the first
        # command tick after key-up. This removes a constant FK offset.
        offset = measured[j] - np.array(rows[j]["tcp"][:3]) * 1000
        at_release = xyz[off] + offset
        event["reference_lead_at_release_mm"] = float(
            np.linalg.norm(reference[j - 1] - at_release)
        )
        event["reference_remaining_mm"] = float(
            np.linalg.norm(reference[last_tick] - reference[j - 1])
        )
        for k in range(off, end - 24):
            if quiet[k : k + 25].all() and ur[k + 24] - ur[k] < 0.049:
                excursions = np.linalg.norm(xyz[off : k + 1] - xyz[off], axis=1)
                peak_index = off + int(np.argmax(excursions))
                event.update(
                    end="rest",
                    release_to_rest_ms=(pc[k] - changed[j]) * 1000,
                    after_release_mm=float(np.linalg.norm(xyz[k] - xyz[off])),
                    max_after_release_mm=float(excursions.max()),
                    time_to_max_ms=float((ur[peak_index] - ur[off]) * 1000),
                    peak_to_final_reference_mm=float(
                        np.linalg.norm(xyz[peak_index] + offset - reference[last_tick])
                    ),
                    delta_mm=(xyz[k] - xyz[start]).tolist(),
                )
                break
        else:
            event["end"] = "next command or session ended before confirmed rest"
    return dict(
        session=path.stem,
        commands=len(t),
        samples=len(trace),
        duration_s=float(ur[-1] - ur[0]),
        telemetry_hz=rate(ur),
        command_hz=rate(t),
        host_publish_hz=rate(sent),
        peak_mm_s=float(max(speed[: last + 1].max(), trip.max()) * 1000),
        tail=tail,
        max_rtde_interval_ms=float(np.diff(ur).max() * 1000) if len(ur) > 1 else None,
        rtde_gaps=int(np.sum(np.diff(ur) > 0.0021)),
        command_interval_ms=stats(np.diff(t) * 1000),
        host_interval_ms=stats(np.diff(sent) * 1000),
        receive_to_report_ms=stats((sent - recv) * 1000),
        seq_gaps=int(np.sum(np.diff([r["seq"] for r in rows]) != 1)),
        new_reference_to_measured_tcp_mm=stats(distance[active]),
        max_joint_following_deg=float(np.degrees(abs(ref - q).max())),
        reasons=dict(Counter(r["reason"] for r in rows if r["reason"])),
        blocked_ticks=sum(r["motion_blocked"] for r in rows),
        nearest_stand_mm=float(clearance[closest, 0]),
        nearest_pair=[near["link"], near["part"]],
        nearest_self_mm=float(clearance[:, 1].min()),
        samples_under_reserve=int(
            (
                (clearance[:, 0] < p.g.stand_margin * 1000)
                | (clearance[:, 1] < p.g.self_margin * 1000)
            ).sum()
        ),
        at_rest_last_25=bool(
            len(quiet) >= 25 and quiet[-25:].all() and ur[-1] - ur[-25] < 0.049
        ),
        actions=actions,
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(
            json.dumps(
                analyze(Path(name)), indent=2, ensure_ascii=False, allow_nan=False
            )
        )
