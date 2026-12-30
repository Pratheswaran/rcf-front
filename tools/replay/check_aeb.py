"""Record the C++ aeb_node's commands during a replay and check them against the Python reference
(perception/rcf/aeb) run on the same tracks and the ego twist each command reports (Week 10).

Every frame must give the same state and critical target; TTC and decelerations within float32 precision.
Per-frame series (speed, TTC, state, tracks) go into the JSON for plot_replay.py. Also reported: frames per state and activation counts (rising edges into FCW / braking), the first numbers
for false activations on nominal driving (a real drive without a collision should not brake).

Example (inside the dev container; normally started by run_aeb_replay.sh):
    python tools/replay/check_aeb.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import rclpy
from rclpy.qos import QoSProfile
from rcf_msgs.msg import AebCommand, TrackedObjectArray

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "perception"))
from rcf.aeb import FCW, PARTIAL_BRAKE, STATE_NAMES, Aeb, Target  # noqa: E402


def stamp_ns(h):
    return h.stamp.sec * 1_000_000_000 + h.stamp.nanosec


def close(a, b, tol):
    if math.isinf(a) or math.isinf(b):
        return math.isinf(a) and math.isinf(b)
    return abs(a - b) <= tol * max(1.0, abs(b))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--idle", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--out", default="outputs/replay/aeb_check.json")
    args = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("check_aeb")
    trks, cmds, last = {}, {}, [0.0]

    def keep(store):
        def cb(m):
            store[stamp_ns(m.header)] = m
            last[0] = time.monotonic()
        return cb

    q = QoSProfile(depth=200)
    node.create_subscription(TrackedObjectArray, "/perception/tracks", keep(trks), q)
    node.create_subscription(AebCommand, "/aeb/command", keep(cmds), q)
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        if last[0] and time.monotonic() - last[0] > args.idle:
            break
    node.destroy_node()
    rclpy.shutdown()

    stamps = sorted(set(trks) & set(cmds))
    print(f"recorded: tracks {len(trks)}, commands {len(cmds)}; complete frames {len(stamps)}")
    if not stamps:
        sys.exit("no complete frames recorded")
    aeb = Aeb()
    mismatch, first = 0, None
    per_state = [0] * 5
    fcw_events = brake_events = 0
    prev = 0
    min_ttc, max_areq = math.inf, 0.0
    series = []                       # per frame, for tools/replay/plot_replay.py
    for s in stamps:
        c = cmds[s]
        targets = [Target(o.track_id, o.position.x, o.position.y, o.velocity.x, o.velocity.y, o.size.x, o.size.y,
                          float(o.existence_probability)) for o in trks[s].objects]
        e = aeb.step(s * 1e-9, float(c.ego_speed), float(c.ego_yaw_rate), targets, bool(c.degraded))
        ok = (c.state == e.state and c.target_track_id == e.target_id and close(c.time_to_collision, e.ttc, 1e-5)
              and close(c.required_deceleration, e.required_decel, 1e-5)
              and close(c.requested_deceleration, e.requested_decel, 1e-6))
        if not ok:
            mismatch += 1
            first = first or (f"t={s}: node {STATE_NAMES[c.state]} track {c.target_track_id} TTC {c.time_to_collision:.3f}"
                              f" vs python {STATE_NAMES[e.state]} track {e.target_id} TTC {e.ttc:.3f}")
        per_state[e.state] += 1
        if e.state == FCW and prev < FCW:
            fcw_events += 1
        if e.state >= PARTIAL_BRAKE and prev < PARTIAL_BRAKE:
            brake_events += 1
        prev = e.state
        series.append({"t": (s - stamps[0]) * 1e-9, "t_abs": s * 1e-9, "stamp_ns": s, "ego_speed": float(c.ego_speed),
                       "ego_yaw_rate": float(c.ego_yaw_rate), "degraded": bool(c.degraded), "state": e.state,
                       "ttc": None if math.isinf(e.ttc) else e.ttc, "required_decel": e.required_decel,
                       "target": e.target_id, "tracks": len(trks[s].objects),
                       # the AEB inputs, so variants (path model, thresholds) can be re-run offline
                       "objs": [[t.track_id, t.x, t.y, t.vx, t.vy, t.length, t.width, t.existence] for t in targets]})
        if e.state >= 1:
            min_ttc = min(min_ttc, e.ttc)
        if e.target_id:
            max_areq = max(max_areq, e.required_decel)
    ok = mismatch == 0
    res = {"frames": len(stamps), "frames_with_mismatch": mismatch, "first_mismatch": first,
           "frames_per_state": dict(zip(STATE_NAMES, per_state)), "fcw_activations": fcw_events,
           "brake_activations": brake_events, "min_ttc_s": None if math.isinf(min_ttc) else min_ttc,
           "max_required_decel": max_areq, "pass": ok, "series": series}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"frames {len(stamps)}, frames with mismatch {mismatch}")
    print("frames per state: " + ", ".join(f"{n} {k}" for n, k in zip(STATE_NAMES, per_state)))
    print(f"activations: FCW {fcw_events}, braking {brake_events}; min in-path TTC {res['min_ttc_s']}, "
          f"max required decel {max_areq:.2f} m/s^2")
    if first:
        print("first mismatch:", first)
    print("AEB REPLAY CHECK:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
