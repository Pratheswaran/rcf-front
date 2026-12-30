#!/usr/bin/env python3
"""Turn a CARLA recording into an animated GIF: front camera with radar detections drawn on top.

Radar points are projected with the camera model and mounting used in the recording, so dots that sit on
guardrails and road edges show that the geometry is right. Colour = range (red near, blue far).
Example (dev container): python tools/carla/bag_to_gif.py --bag outputs/carla/sim_bag_30s
"""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", default="outputs/carla/sim_bag_30s")
    ap.add_argument("--fov", type=float, default=64.0, help="camera horizontal FOV used in the recording")
    ap.add_argument("--cam", type=float, nargs=3, default=[1.5, 0.0, 1.6], help="camera x y z on the vehicle")
    ap.add_argument("--radar", type=float, nargs=3, default=[2.3, 0.0, 0.6], help="radar x y z on the vehicle")
    ap.add_argument("--every", type=int, default=2, help="use every n-th frame")
    ap.add_argument("--out", default="outputs/carla/sim_drive.gif")
    a = ap.parse_args()

    images, radar = {}, {}
    with AnyReader([Path(a.bag)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        conns = [c for c in r.connections if c.topic.endswith(("front_camera/image", "front_radar/point_cloud"))]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            t = round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 3)
            if c.topic.endswith("image"):
                images[t] = (m.width, m.height, bytes(m.data))
            else:
                n = m.width * m.height
                radar[t] = np.frombuffer(bytes(m.data), np.float32).reshape(n, m.point_step // 4)[:, :4] if n else np.zeros((0, 4))

    stamps = sorted(images)[:: a.every]
    rstamps = np.array(sorted(radar))
    frames, hits, total = [], 0, 0
    for t in stamps:
        w, h, data = images[t]
        rgb = np.frombuffer(data, np.uint8).reshape(h, w, 4)[:, :, 2::-1]
        img = Image.fromarray(np.ascontiguousarray(rgb))
        fx = (w / 2) / math.tan(math.radians(a.fov) / 2)
        pts = radar[rstamps[np.argmin(np.abs(rstamps - t))]] if len(rstamps) else np.zeros((0, 4))
        d = ImageDraw.Draw(img)
        for x, y, z, _v in pts:  # radar frame: x forward, y left, z up
            xc = x + a.radar[0] - a.cam[0]
            yc = y + a.radar[1] - a.cam[1]
            zc = z + a.radar[2] - a.cam[2]
            if xc < 1.0:
                continue
            u, v = w / 2 - fx * yc / xc, h / 2 - fx * zc / xc
            total += 1
            if 0 <= u < w and 0 <= v < h:
                hits += 1
                rng = math.hypot(x, y)
                f = min(rng / 70.0, 1.0)
                col = (int(255 * (1 - f)), 60, int(255 * f))
                d.ellipse([u - 6, v - 6, u + 6, v + 6], outline=col, width=3)
        d.rectangle([0, 0, 520, 44], fill=(0, 0, 0))
        d.text((10, 8), f"CARLA Town04  sim t = {t:7.2f} s   radar detections: {len(pts)}", fill=(255, 255, 255))
        d.text((10, 24), "front camera 1600x900, radar dots coloured by range (red near, blue far)", fill=(200, 200, 200))
        frames.append(img.resize((w // 2, h // 2), Image.BILINEAR))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(100 * a.every), loop=0)
    frames[len(frames) // 2].save(out.with_suffix(".png"))
    print(f"{len(frames)} frames -> {out} and {out.with_suffix('.png')}")
    print(f"radar points projected into the image: {hits} of {total} in front of the camera")


if __name__ == "__main__":
    main()
