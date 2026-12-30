#!/usr/bin/env python3
"""ROS 2 node: CARLA native topics -> production interface (ADR-0016..0018).

Conversions live in rcf.sim.carla_adapter (unit-tested). This node only moves messages.
Subscribes  /carla/ego/front_camera/image        sensor_msgs/Image (bgra8)
            /carla/ego/front_radar/point_cloud   sensor_msgs/PointCloud2 (x y z velocity azimuth altitude depth)
            /vehicle/twist                       geometry_msgs/TwistStamped (from the simulation driver = CAN)
Publishes   /camera/front/camera_info            sensor_msgs/CameraInfo (K from the field of view)
            /camera/front/image/compressed       sensor_msgs/CompressedImage (JPEG, frame cam_front)
            /radar/front/points                  sensor_msgs/PointCloud2 (x y z rcs vx vy vx_comp vy_comp dyn_prop)
A radar scan waits (up to 0.3 s) for the vehicle twist of its own tick: CARLA publishes the scan during
the tick, the driver publishes the twist after it.
"""
import io
import json
import pathlib
import statistics
import time
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from PIL import Image as PILImage
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField

from rcf.sim.carla_adapter import RADAR_CLOUD_FIELDS, RadarConfig, bgra_to_rgb, camera_matrix, convert_radar


def ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class Adapter:
    def __init__(self, node):
        p = node.declare_parameter
        self.node = node
        self.hfov = p("camera_hfov_deg", 64.56).value
        self.quality = p("jpeg_quality", 90).value
        self.cfg = RadarConfig(sim_dt=p("sim_dt", 0.05).value, sensor_tick=p("radar_sensor_tick", 0.1).value)
        self.stats_path = p("stats_out", "outputs/carla/adapter_stats.json").value
        qos = QoSProfile(depth=10)
        self.pub_info = node.create_publisher(CameraInfo, "/camera/front/camera_info", qos)
        self.pub_img = node.create_publisher(CompressedImage, "/camera/front/image/compressed", qos)
        self.pub_radar = node.create_publisher(PointCloud2, "/radar/front/points", qos)
        node.create_subscription(Image, "/carla/ego/front_camera/image", self.on_image, qos_profile_sensor_data)
        node.create_subscription(PointCloud2, "/carla/ego/front_radar/point_cloud", self.on_radar,
                                 qos_profile_sensor_data)
        node.create_subscription(TwistStamped, "/vehicle/twist", self.on_twist, QoSProfile(depth=200))
        self.twists = deque(maxlen=400)
        self.pending = deque()
        self.first_radar = True
        self.jpeg_ms = []
        self.s = {"images": 0, "bad_encoding": 0, "scans_in": 0, "first_scan_dropped": 0, "scans_out": 0,
                  "det_in": 0, "det_absurd": 0, "det_ground": 0, "det_out": 0,
                  "twist_exact": 0, "twist_nearest": 0, "twist_missing": 0}

    def on_image(self, m):
        t0 = time.perf_counter()
        if m.encoding.lower() not in ("bgra8", "bgra"):
            self.s["bad_encoding"] += 1
            return
        rgb = bgra_to_rgb(bytes(m.data), m.width, m.height, m.step)
        buf = io.BytesIO()
        PILImage.fromarray(rgb).save(buf, format="JPEG", quality=self.quality)
        K = camera_matrix(m.width, m.height, self.hfov)
        info = CameraInfo()
        info.header.stamp, info.header.frame_id = m.header.stamp, "cam_front"
        info.width, info.height, info.distortion_model = m.width, m.height, "plumb_bob"
        info.d = [0.0] * 5
        info.k = [float(x) for x in K.flatten()]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [K[0, 0], 0.0, K[0, 2], 0.0, 0.0, K[1, 1], K[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0]
        self.pub_info.publish(info)
        out = CompressedImage()
        out.header.stamp, out.header.frame_id, out.format = m.header.stamp, "cam_front", "jpeg"
        out.data = buf.getvalue()
        self.pub_img.publish(out)
        self.s["images"] += 1
        self.jpeg_ms.append(1000 * (time.perf_counter() - t0))

    def on_twist(self, m):
        self.twists.append((ns(m.header.stamp), m.twist.linear.x, m.twist.linear.y, m.twist.angular.z))
        self.flush()

    def on_radar(self, m):
        self.s["scans_in"] += 1
        if self.first_radar:            # compares against a pre-attach position (ADR-0018)
            self.first_radar = False
            self.s["first_scan_dropped"] += 1
            return
        n = m.width * m.height
        pts = np.frombuffer(bytes(m.data), np.float32).reshape(n, m.point_step // 4)[:, :4] if n else np.zeros((0, 4))
        self.pending.append((m.header.stamp, pts.copy(), time.monotonic()))
        self.flush()

    def twist_for(self, st):
        if not self.twists:
            return None, "twist_missing"
        arr = np.array([t[0] for t in self.twists])
        k = int(np.argmin(np.abs(arr - st)))
        if arr[k] == st:
            return self.twists[k], "twist_exact"
        if abs(arr[k] - st) < 60_000_000:
            return self.twists[k], "twist_nearest"
        return None, "twist_missing"

    def flush(self):
        latest = self.twists[-1][0] if self.twists else None
        while self.pending:
            stamp, pts, arrival = self.pending[0]
            if (latest is None or latest < ns(stamp)) and time.monotonic() - arrival < 0.3:
                break
            self.pending.popleft()
            tw, kind = self.twist_for(ns(stamp))
            self.s[kind] += 1
            if tw is None:
                continue
            cols, st = convert_radar(pts, tw[1], tw[2], tw[3], self.cfg)
            for k in ("in", "absurd", "ground", "out"):
                self.s["det_" + k] += st[k]
            arr = (np.stack([cols[k].astype(np.float32) for k in RADAR_CLOUD_FIELDS], axis=1)
                   if st["out"] else np.zeros((0, len(RADAR_CLOUD_FIELDS)), np.float32))
            pc = PointCloud2()
            pc.header.stamp, pc.header.frame_id = stamp, "radar_front"
            pc.height, pc.width = 1, int(len(arr))
            pc.fields = [PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                         for i, k in enumerate(RADAR_CLOUD_FIELDS)]
            pc.is_bigendian, pc.point_step = False, 4 * len(RADAR_CLOUD_FIELDS)
            pc.row_step, pc.is_dense = pc.point_step * pc.width, True
            pc.data = arr.tobytes()
            self.pub_radar.publish(pc)
            self.s["scans_out"] += 1

    def write_stats(self):
        res = dict(self.s)
        if self.jpeg_ms:
            res["camera_convert_ms_p50_p95"] = [round(statistics.median(self.jpeg_ms), 1),
                                                round(float(np.percentile(self.jpeg_ms, 95)), 1)]
        pathlib.Path(self.stats_path).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(self.stats_path).write_text(json.dumps(res, indent=2))


def main():
    rclpy.init()
    node = rclpy.create_node("carla_adapter")
    ad = Adapter(node)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
            ad.flush()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        ad.write_stats()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
