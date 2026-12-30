#!/usr/bin/env python3
"""Measure CARLA 0.9.16 GPU memory per map, with a clean server start for each map.

Writes outputs/carla/vram_probe.json and outputs/carla/vram_probe.png.
"""
import argparse
import json
import pathlib
import statistics
import subprocess
import time

import carla

IMAGE = "carlasim/carla:0.9.16"


def sh(cmd, check=True):
    return subprocess.run(cmd, shell=True, check=check,
                          capture_output=True, text=True).stdout.strip()


def gpu():
    out = sh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu "
             "--format=csv,noheader,nounits")
    used, total, util = (int(x) for x in out.splitlines()[0].split(","))
    return used, total, util


def wait_server(timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            c = carla.Client("localhost", 2000)
            c.set_timeout(10)
            c.get_world()
            return c
        except RuntimeError:
            time.sleep(3)
    raise SystemExit(f"CARLA did not answer within {timeout_s} s")


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = res["maps"]
    names = [r["map"] for r in rows]
    vals = [r["carla_mib"] / 1024 for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, vals, color="#2a6fdb", width=0.55)
    ax.axhline(res["gpu_total_mib"] / 1024, color="#444", lw=1)
    ax.text(len(names) - 0.5, res["gpu_total_mib"] / 1024, "GPU total",
            va="bottom", fontsize=9, color="#444")
    ax.axhline(4.0, color="#c0392b", lw=1.5, ls="--")
    ax.text(len(names) - 0.5, 4.0, "target <= 4 GB", va="bottom",
            fontsize=9, color="#c0392b")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.1f} GB",
                ha="center", fontsize=10)
    ax.set_ylabel("GPU memory used by CARLA (GB)")
    ax.set_ylim(0, res["gpu_total_mib"] / 1024 + 0.8)
    ax.set_xlim(-0.6, len(names) + 0.6)
    ax.set_title(f"CARLA 0.9.16 GPU memory per map (quality {res['quality']}, "
                 f"off-screen)", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="+",
                    default=["Town10HD_Opt", "Town04", "Town06", "Town01"])
    ap.add_argument("--quality", default="Low")
    ap.add_argument("--settle", type=float, default=20)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--out", default="outputs/carla/vram_probe.json")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sh("docker rm -f carla", check=False)
    time.sleep(3)
    idle, total, _ = gpu()
    res = {"image": IMAGE, "quality": a.quality, "gpu_total_mib": total,
           "idle_mib": idle, "settle_s": a.settle, "samples": a.samples,
           "date": time.strftime("%Y-%m-%d %H:%M"), "maps": []}

    for m in a.maps:
        print(f"--- {m}: starting CARLA ...", flush=True)
        sh(f"docker run -d --rm --name carla --gpus all --net=host "
           f"-e NVIDIA_DRIVER_CAPABILITIES=all {IMAGE} bash CarlaUE4.sh "
           f"-RenderOffScreen -nosound "
           f"-quality-level={a.quality}")
        try:
            client = wait_server()
            client.set_timeout(120)
            avail = sorted(x.split("/")[-1] for x in client.get_available_maps())
            res["available_maps"] = avail
            if m not in avail:
                print(f"    {m} is not in this image; available: {avail}", flush=True)
                continue
            world = client.get_world()
            if not world.get_map().name.endswith("/" + m):
                world = client.load_world(m)
            loaded = world.get_map().name
            time.sleep(a.settle)
            s = []
            for _ in range(a.samples):
                s.append(gpu())
                time.sleep(1)
        finally:
            sh("docker stop carla", check=False)
            time.sleep(5)
        mem = [x[0] for x in s]
        util = [x[2] for x in s]
        row = {"map": m, "loaded": loaded,
               "map_ok": loaded.endswith("/" + m),
               "used_mib_median": statistics.median(mem),
               "used_mib_max": max(mem),
               "carla_mib": statistics.median(mem) - idle,
               "gpu_util_median": statistics.median(util)}
        res["maps"].append(row)
        print(f"    loaded {loaded}  CARLA uses {row['carla_mib']:.0f} MiB  "
              f"(GPU load {row['gpu_util_median']:.0f}%)"
              f"{'' if row['map_ok'] else '  <-- WRONG MAP LOADED'}", flush=True)

    out.write_text(json.dumps(res, indent=2))
    plot(res, out.with_suffix(".png"))
    print(f"\nidle GPU memory before CARLA: {idle} MiB of {total} MiB")
    print(f"{'map':<14}{'CARLA MiB':>10}{'left MiB':>10}{'load %':>8}")
    for r in res["maps"]:
        print(f"{r['map']:<14}{r['carla_mib']:>10.0f}"
              f"{total - r['used_mib_median']:>10.0f}{r['gpu_util_median']:>8.0f}")
    print(f"\nsaved {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
