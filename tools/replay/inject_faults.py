"""Write a copy of a recording with one sensor fault switched on for a time window (fault-injection bags).

Fault cases (onset `--start` seconds after the first message, for `--duration` seconds):
  cam_black     every camera frame black (link loss / sensor failure delivering empty frames)    TC-CAM-06
  cam_blockage  opaque blockage over 50 % of the image, same pattern every frame (mud, snow)    TC-CAM-02 sev 5
  cam_blur      defocus / fogged lens, Gaussian sigma 5 px @ 800 px                             TC-CAM-03 sev 4
  cam_glare     low sun: bloom + veil, same sun position every frame                            TC-CAM-04 sev 4
  cam_dropout   camera stream stops (no image, no camera_info): only a watchdog can see this
  cam_frozen    the last good image is re-sent with new time stamps (stuck frame buffer)
  radar_loss    radar stream stops (no /radar/front/points)
Camera faults are applied to the full-resolution image with rcf.corruptions (the robustness matrix) and
re-encoded as JPEG (quality 95). Every other message is copied byte for byte. A sidecar <out>.fault.json
records the case and the stamps of the first and last affected sample, so latencies are measured from the
moment the fault becomes observable, not from a round number.

Example (inside the dev container):
    python tools/replay/inject_faults.py --bag outputs/mcap/scene-0061 --fault cam_black \
        --out outputs/mcap_faults/scene-0061_cam_black
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import StoragePlugin, Writer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
from rcf.corruptions import apply  # noqa: E402
from rcf.data import mcap_export as m  # noqa: E402

CAM, INFO, RADAR = "/camera/front/image/compressed", "/camera/front/camera_info", "/radar/front/points"
CORRUPT = {"cam_black": ("cam_frame_loss", 5), "cam_blockage": ("cam_blockage", 5),
           "cam_blur": ("cam_blur", 4), "cam_glare": ("cam_glare", 4)}
WHEEL = "/vehicle/wheel_speeds"
# wheel faults (v1.1, REQ_SYS_008; as tools/ego/consistency_study.py): +2 m/s spin for 2 s / 0.6 s, tyre +8 %, frozen
WHEEL_FAULTS = {"wheel_slip2": 2.0, "wheel_slip06": 0.6, "wheel_tyre8": None, "wheel_frozen": None}
WHEEL_RADIUS_M = 0.302                    # ego_motion / radar_health default: rpm <-> m/s
FAULTS = tuple(CORRUPT) + ("cam_dropout", "cam_frozen", "radar_loss") + tuple(WHEEL_FAULTS)
TOPIC = {f: (RADAR if f == "radar_loss" else WHEEL if f in WHEEL_FAULTS else CAM) for f in FAULTS}


def stamp_ns(st) -> int:
    return int(st.sec) * 1_000_000_000 + int(st.nanosec)


def corrupt_jpeg(jpeg: bytes, name: str, severity: int, seed: int) -> bytes:
    img = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")).transpose(2, 0, 1)
    rng = np.random.default_rng(seed)          # same seed every frame: a static blockage / sun position
    out = apply({"image": img}, name, severity, rng)["image"].transpose(1, 2, 0)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(out)).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bag", default="outputs/mcap/scene-0061")
    ap.add_argument("--fault", required=True, choices=FAULTS)
    ap.add_argument("--start", type=float, default=8.0, help="fault onset [s after the first message]")
    ap.add_argument("--duration", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)                     # rosbags refuses to overwrite
    out.parent.mkdir(parents=True, exist_ok=True)

    if WHEEL_FAULTS.get(args.fault):        # the slip faults have their own duration
        args.duration = WHEEL_FAULTS[args.fault]
    affected, dropped, last_good, frozen_rpm = [], 0, None, None
    with AnyReader([Path(args.bag)]) as reader, Writer(out, version=8, storage_plugin=StoragePlugin.MCAP) as writer:
        conns = {}
        t_first = None
        for conn, t, raw in reader.messages():
            t_first = t if t_first is None else t_first
            in_window = t_first + args.start * 1e9 <= t < t_first + (args.start + args.duration) * 1e9
            topic = conn.topic
            if in_window and topic == TOPIC[args.fault] or (in_window and args.fault == "cam_dropout" and topic == INFO):
                msg = reader.deserialize(raw, conn.msgtype)
                st = stamp_ns(msg.header.stamp)
                if topic != INFO:
                    affected.append(st)
                if args.fault in ("cam_dropout", "radar_loss"):
                    dropped += topic != INFO
                    continue
                us = st // 1000
                if args.fault in WHEEL_FAULTS:
                    rpm = np.asarray(msg.velocity, dtype=np.float64)
                    if args.fault == "wheel_frozen":
                        frozen_rpm = rpm if frozen_rpm is None else frozen_rpm
                        rpm = frozen_rpm
                    elif args.fault == "wheel_tyre8":
                        rpm = rpm * 1.08
                    else:
                        rpm = rpm + 2.0 * 60.0 / (2.0 * np.pi * WHEEL_RADIUS_M)
                    raw = m.serialize(m.wheel_speeds(us, *rpm[:4]))
                    if topic not in conns:
                        conns[topic] = writer.add_connection(topic, conn.msgtype, typestore=m.TYPESTORE)
                    writer.write(conns[topic], t, raw)
                    continue
                if args.fault == "cam_frozen":
                    jpeg = last_good
                else:
                    jpeg = corrupt_jpeg(bytes(msg.data), *CORRUPT[args.fault], args.seed)
                raw = m.serialize(m.compressed_image(us, msg.header.frame_id, jpeg))
            elif topic == CAM:
                last_good = bytes(reader.deserialize(raw, conn.msgtype).data)
            if topic not in conns:
                conns[topic] = writer.add_connection(topic, conn.msgtype, typestore=m.TYPESTORE)
            writer.write(conns[topic], t, raw)
    if not affected:
        sys.exit("no message fell into the fault window")
    info = {"fault": args.fault, "source_bag": args.bag, "start_s": args.start, "duration_s": args.duration,
            "topic": TOPIC[args.fault], "first_affected_ns": affected[0], "last_affected_ns": affected[-1],
            "affected": len(affected), "dropped": dropped,
            "corruption": CORRUPT.get(args.fault), "seed": args.seed}
    Path(str(out) + ".fault.json").write_text(json.dumps(info, indent=1))
    print(f"{args.fault}: {len(affected)} {TOPIC[args.fault]} messages affected "
          f"({'dropped' if dropped else 'modified'}), {(affected[-1] - affected[0]) * 1e-9:.2f} s -> {out}")


if __name__ == "__main__":
    main()
