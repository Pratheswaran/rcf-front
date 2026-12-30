"""Golden files for the C++ safety monitor core (ros2_ws/src/rcf_safety_monitor) from the Python reference
rcf.monitor: camera health metrics, the per-frame assessment and the debouncing mode state machine.

--synthetic   deterministic 800x448 test patterns defined by integer formulas that the C++ test re-creates
              (only the expected numbers are stored; committed, used in CI)
--real N      N validation images as the fusion node sees them (cache JPEG -> 800x448), clean and with
              camera corruptions; raw RGB files + expected numbers (nuScenes-derived: git-ignored)

Example (inside the dev container):
    python tools/golden/make_monitor_golden.py --synthetic
    python tools/golden/make_monitor_golden.py --real 24
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "perception"))
from rcf.monitor import (DEFAULT_THRESHOLDS, DEGRADED, FALLBACK_CAMERA, FALLBACK_RADAR, NOMINAL, UNAVAILABLE,  # noqa: E402
                         ModeStateMachine, assess, camera_health)

GOLDEN = ROOT / "ros2_ws/src/rcf_safety_monitor/test/golden"
MODES = [NOMINAL, DEGRADED, FALLBACK_RADAR, FALLBACK_CAMERA, UNAVAILABLE]
REASONS = {"cam_featureless": 1, "cam_dark": 2, "cam_saturated": 4, "cam_blur": 8}
W, H = 800, 448


def lcg(n, seed):
    out = np.empty(n, np.uint32)
    s = seed
    for i in range(n):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = (s >> 16) & 255
    return out


def pattern(pid: int) -> np.ndarray:
    """(3, H, W) uint8; the same integer formulas are in test_monitor.cpp (makePattern)."""
    y, x = np.mgrid[0:H, 0:W].astype(np.int64)
    img = np.zeros((3, H, W), np.int64)
    for c in range(3):
        if pid == 0:                                   # horizontal gradient + channel offset: smooth, no texture
            img[c] = (x * 255 // (W - 1) + 20 * c) % 256
        elif pid == 1:                                 # checkerboard 16 px: high contrast, sharp
            img[c] = ((x // 16 + y // 16) % 2) * 200 + 20 + 10 * c
        elif pid == 2:                                 # pseudo-random noise (LCG, row-major, per channel seed)
            img[c] = lcg(W * H, 7 + c).reshape(H, W)
        elif pid == 3:                                 # black: camera lost
            img[c] = 0
        elif pid == 4:                                 # near white: saturated, no contrast -> lost
            img[c] = 252
        elif pid == 5:                                 # dark checkerboard 0 / 12: dark (and soft edges)
            img[c] = ((x // 16 + y // 16) % 2) * 12
        elif pid == 6:                                 # 40 px blocks of random level: few edges -> blurred
            blk = lcg((H // 40 + 1) * (W // 40 + 1), 13 + c).reshape(H // 40 + 1, W // 40 + 1)
            img[c] = blk[y // 40, x // 40]
        elif pid == 7:                                 # checkerboard 100 / 255: half the image saturated
            img[c] = ((x // 16 + y // 16) % 2) * 155 + 100
        elif pid == 8:                                 # uniform grey with texture only in the right fifth
            img[c] = np.where(x < 640, 128, ((x // 16 + y // 16) % 2) * 200 + 20)
        elif pid == 9:                                 # many 4x4 blocks exactly at the dark (20) / saturated (250)
            n = lcg(W * H, 23 + c).reshape(H, W)       # limits: tie handling must agree between the languages
            img[c] = np.where(n % 2 == 0, 20, n % 40)
            img[c][200:, 400:] = np.where(n[200:, 400:] % 3 == 0, 250, 245 + n[200:, 400:] % 11)
    return img.astype(np.uint8)


def write_case(f, name, source, img, radar_points):
    m = camera_health(img, DEFAULT_THRESHOLDS)
    a = assess({"image": img, "radar": np.zeros((radar_points, 8))})
    mask = sum(REASONS[r] for r in a["reasons"])
    f.write(f"case {name} {source} {radar_points}\n")
    f.write("metrics " + " ".join(repr(m[k]) for k in ("std", "mean", "dark_frac", "saturated_frac",
                                                          "featureless_frac", "sharpness")) + "\n")
    f.write(f"assess {MODES.index(a['mode'])} {int(a['camera_lost'])} {int(a['radar_lost'])} {mask}\n")
    return a


def write_state_machine(f, seed=3, n=400):
    """Random per-frame inputs with bursts of losses; expected active modes from ModeStateMachine."""
    rng = random.Random(seed)
    sm = ModeStateMachine()
    f.write(f"sm {n}\n")
    cam_lost = rad_lost = False
    for _ in range(n):
        if rng.random() < 0.12:
            cam_lost = not cam_lost
        if rng.random() < 0.08:
            rad_lost = not rad_lost
        degraded = rng.random() < 0.2
        if cam_lost and rad_lost:
            mode = UNAVAILABLE
        elif cam_lost:
            mode = FALLBACK_RADAR
        elif rad_lost:
            mode = FALLBACK_CAMERA
        else:
            mode = DEGRADED if degraded else NOMINAL
        active = sm.step({"camera_lost": cam_lost, "radar_lost": rad_lost, "mode": mode})
        f.write(f"{int(cam_lost)} {int(rad_lost)} {MODES.index(mode)} {MODES.index(active)}\n")


def header(f, n):
    t = DEFAULT_THRESHOLDS
    f.write(f"monitor_golden v1 {n}\n")
    f.write(f"thr {t.cam_lost_std!r} {t.cam_featureless_frac!r} {t.cam_tile_std!r} {t.cam_dark_frac!r} "
            f"{t.cam_saturated_frac!r} {t.cam_sharpness!r} {t.radar_lost_points}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--real", type=int, default=0)
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1_causal")
    args = ap.parse_args()
    GOLDEN.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        path = GOLDEN / "monitor_synthetic.txt"
        with open(path, "w") as f:
            header(f, 10 + 1)
            modes = [write_case(f, f"pattern{p}", f"pattern:{p}", pattern(p), 120)["mode"] for p in range(10)]
            write_case(f, "radar_lost", "pattern:1", pattern(1), 0)
            write_state_machine(f)
        print(f"wrote {path}: 11 image cases (modes {modes}), 400 state-machine frames")
    if args.real:
        from rcf.corruptions import apply as apply_corruption
        from rcf.data.sample_cache import iter_caches
        from rcf.models.bev import BevGrid
        from rcf.train.cache_dataset import record_to_sample
        real = GOLDEN / "monitor_real"
        real.mkdir(exist_ok=True)
        grid = BevGrid()
        corr = ["cam_blur", "cam_low_light", "cam_glare", "cam_blockage", "cam_water", "cam_frame_loss"]
        path = GOLDEN / "monitor_nuscenes.txt"
        cases = []
        for i, rec in enumerate(iter_caches([Path(args.cache)], split="val")):
            if i % 250:
                continue
            s = record_to_sample(rec, grid, use_image=True)
            k = len(cases)
            name = f"real{k:02d}_clean" if k % 2 == 0 else f"real{k:02d}_{corr[(k // 2) % len(corr)]}"
            img = s["image"]
            if k % 2:
                c = apply_corruption(s, corr[(k // 2) % len(corr)], 3, np.random.default_rng(k))
                img = c["image"]
            cases.append((name, img, len(s["radar"])))
            if len(cases) >= args.real:
                break
        with open(path, "w") as f:
            header(f, len(cases))
            for name, img, n in cases:
                np.ascontiguousarray(img.transpose(1, 2, 0)).tofile(real / f"{name}.rgb")   # interleaved RGB
                write_case(f, name, f"file:monitor_real/{name}.rgb", img, n)
        print(f"wrote {path}: {len(cases)} real cases ({sum('clean' in c[0] for c in cases)} clean)")


if __name__ == "__main__":
    main()
