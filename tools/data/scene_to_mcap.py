"""Convert one nuScenes scene (front camera + front radar + CAN + labels) into a ROS 2 MCAP recording.

Uses the full-rate sensor streams (camera ~12 Hz, radar ~13 Hz), not only the 2 Hz keyframes,
so the recording plays back like the real car's data. Open the result in Foxglove.
For trainval only camera keyframes were downloaded (stream-and-prune, Week 4): --camera-keyframes-only
exports the 2 Hz camera keyframes with the full-rate radar and CAN streams. Several scenes, or a whole
official split, can be exported in one process (the dataset index loads once).

Example (inside the dev container):
    python tools/data/scene_to_mcap.py --version v1.0-mini --scene scene-0061
    python tools/data/scene_to_mcap.py --version v1.0-trainval --split val --camera-keyframes-only \
        --require-can --out outputs/mcap_campaign
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud
from rosbags.rosbag2 import StoragePlugin, Writer

from rcf.data import mcap_export as m
from rcf.data.front_zone import class_group
from rcf.data.nuscenes_front import CAMERA, IMAGE_HEIGHT, IMAGE_WIDTH, RADAR, RADAR_FIELDS

FIELD = {name: i for i, name in enumerate(RADAR_FIELDS)}
FRAMES = {CAMERA: "cam_front", RADAR: "radar_front"}


def sensor_chain(nusc: NuScenes, first_sample_token: str, channel: str):
    """All sample_data records of one sensor in a scene, keyframes and sweeps, in time order."""
    sd = nusc.get("sample_data", nusc.get("sample", first_sample_token)["data"][channel])
    while sd["prev"]:
        sd = nusc.get("sample_data", sd["prev"])
    while True:
        yield sd
        if not sd["next"]:
            break
        sd = nusc.get("sample_data", sd["next"])


def tf_for(nusc: NuScenes, sd: dict):
    """world->base_link at this sensor timestamp, plus base_link->sensor (fixed mounting)."""
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    cal = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    t = sd["timestamp"]
    return m.tf_message([
        m.transform_stamped(t, "world", "base_link", pose["translation"], pose["rotation"]),
        m.transform_stamped(t, "base_link", FRAMES[sd["channel"]], cal["translation"], cal["rotation"]),
    ])


def collect(nusc: NuScenes, can: NuScenesCanBus | None, scene: dict, root: Path, camera_keyframes_only=False):
    """Return a list of (timestamp_us, topic, message), not yet sorted."""
    out = []
    first = scene["first_sample_token"]

    for sd in sensor_chain(nusc, first, CAMERA):
        if camera_keyframes_only and not sd["is_key_frame"]:
            continue
        t = sd["timestamp"]
        cal = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        jpeg = (root / sd["filename"]).read_bytes()  # original JPEG, no re-encoding
        out += [(t, "/tf", tf_for(nusc, sd)),
                (t, "/camera/front/image/compressed", m.compressed_image(t, "cam_front", jpeg)),
                (t, "/camera/front/camera_info",
                 m.camera_info(t, "cam_front", np.array(cal["camera_intrinsic"]), IMAGE_WIDTH, IMAGE_HEIGHT))]

        if sd["is_key_frame"]:  # labels exist only at keyframes (2 Hz)
            boxes, groups = [], []
            for box in nusc.get_boxes(sd["token"]):  # world frame
                group = class_group(box.name)
                if group is not None:
                    boxes.append(box)
                    groups.append(group)
            out.append((t, "/perception/gt_boxes", m.box_marker_array(t, "world", boxes, groups)))

    for sd in sensor_chain(nusc, first, RADAR):
        t = sd["timestamp"]
        pts = RadarPointCloud.from_file(str(root / sd["filename"])).points.T  # (N, 18), radar frame
        cols = {k: pts[:, FIELD[k]] for k in m.RADAR_CLOUD_FIELDS}
        out += [(t, "/tf", tf_for(nusc, sd)),
                (t, "/radar/front/points", m.pointcloud2(t, "radar_front", cols))]

    if can is not None:
        for msg in can.get_messages(scene["name"], "pose", print_warnings=False):
            t = msg["utime"]
            out.append((t, "/vehicle/twist",
                        m.twist_stamped(t, "base_link", msg["vel"], msg["rotation_rate"])))
        for msg in can.get_messages(scene["name"], "zoe_veh_info", print_warnings=False):
            t = msg["utime"]
            out.append((t, "/vehicle/wheel_speeds",
                        m.wheel_speeds(t, msg["FL_wheel_speed"], msg["FR_wheel_speed"],
                                       msg["RL_wheel_speed"], msg["RR_wheel_speed"])))
        for msg in can.get_messages(scene["name"], "ms_imu", print_warnings=False):
            out.append((msg["utime"], "/vehicle/imu", m.imu(msg["utime"], msg["rotation_rate"], msg["linear_accel"])))
        for msg in can.get_messages(scene["name"], "steeranglefeedback", print_warnings=False):
            out.append((msg["utime"], "/vehicle/steering", m.steering(msg["utime"], msg["value"])))
    return out


def export(nusc, can_api, scene, root: Path, out_dir: Path, camera_keyframes_only: bool, require_can: bool):
    can = can_api
    if can is not None and scene["name"] in [f"scene-{i:04d}" for i in can.can_blacklist]:
        print(f"Note: {scene['name']} has no usable CAN data (nuScenes blacklist); skipping CAN topics.")
        can = None
    if can is None and require_can:
        print(f"SKIP {scene['name']}: no CAN data (the C++ chain needs wheel speeds)")
        return False
    records = collect(nusc, can, scene, root, camera_keyframes_only)
    records.sort(key=lambda r: r[0])

    bag_dir = out_dir / scene["name"]
    if bag_dir.exists():
        shutil.rmtree(bag_dir)  # rosbags refuses to overwrite
    bag_dir.parent.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    with Writer(bag_dir, version=8, storage_plugin=StoragePlugin.MCAP) as writer:
        conns = {}
        for t, topic, msg in records:
            if topic not in conns:
                conns[topic] = writer.add_connection(topic, msg.__msgtype__, typestore=m.TYPESTORE)
            writer.write(conns[topic], t * 1000, m.serialize(msg))  # microseconds -> nanoseconds
            counts[topic] = counts.get(topic, 0) + 1

    duration = (records[-1][0] - records[0][0]) * 1e-6
    size_mb = sum(f.stat().st_size for f in bag_dir.iterdir()) / 1e6
    print(f"\nWrote {bag_dir}  ({duration:.1f} s of driving, {size_mb:.0f} MB)")
    for topic in sorted(counts):
        print(f"  {topic:<34}{counts[topic]:>6} msgs  ~{counts[topic] / duration:5.1f} Hz")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--scene", nargs="+", default=None, help="scene name(s); default scene-0061")
    ap.add_argument("--split", default=None, help="official split, e.g. val or mini_val (instead of --scene)")
    ap.add_argument("--camera-keyframes-only", action="store_true")
    ap.add_argument("--require-can", action="store_true", help="skip scenes without CAN data")
    ap.add_argument("--out", default="outputs/mcap")
    args = ap.parse_args()

    root = Path(args.root)
    nusc = NuScenes(version=args.version, dataroot=str(root), verbose=False)
    by_name = {s["name"]: s for s in nusc.scene}
    if args.split:
        from nuscenes.utils.splits import create_splits_scenes
        names = [n for n in create_splits_scenes()[args.split] if n in by_name]
    else:
        names = args.scene or ["scene-0061"]
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise SystemExit(f"Unknown scene(s) {unknown}. Available: {sorted(by_name)}")

    try:
        can = NuScenesCanBus(dataroot=str(root))
    except Exception as exc:  # CAN expansion not installed
        print(f"Note: CAN bus data not available ({exc}); skipping CAN topics.")
        can = None

    done, skipped = 0, []
    for name in names:
        if export(nusc, can, by_name[name], root, Path(args.out), args.camera_keyframes_only, args.require_can):
            done += 1
        else:
            skipped.append(name)
    if len(names) > 1:
        print(f"\nexported {done} of {len(names)} scenes; skipped (no CAN) {len(skipped)}: {' '.join(skipped)}")


if __name__ == "__main__":
    main()
