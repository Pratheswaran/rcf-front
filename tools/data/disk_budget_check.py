#!/usr/bin/env python3
"""Disk budget check: compare project folders against the plan's disk budget and guard free space.

Runs on the host with the standard library only. Exit code 1 if free space is below the minimum,
so `make` stops data jobs before the disk fills up. Over-budget items are reported as warnings.

    python3 tools/data/disk_budget_check.py            # uses tools/data/disk_budget.json
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

UNITS = {"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "kB": 1e3}


def folder_bytes(path: Path) -> int:
    """Actual disk usage of a folder (allocated blocks), 0 if it does not exist."""
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path, onerror=lambda e: None):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
                total += st.st_blocks * 512
            except OSError:
                pass
    return total


def parse_size(text: str) -> float:
    m = re.match(r"([\d.]+)\s*([kKMGT]?B)", text.strip())
    return float(m.group(1)) * UNITS.get(m.group(2), UNITS.get(m.group(2).upper(), 1)) if m else 0.0


def docker_bytes() -> float:
    """Disk used by Docker: images, containers and volumes, plus only the RECLAIMABLE part of the build
    cache. Build-cache entries that point to layers of an existing image are the same bytes on disk; adding
    their full size double-counts them (46.5 GB reported vs 27 GB real after the Week 9 rebuild)."""
    try:
        out = subprocess.run(["docker", "system", "df", "--format", "{{.Type}}\t{{.Size}}\t{{.Reclaimable}}"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return float("nan")
    total = 0.0
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        kind, size, reclaimable = parts[0].strip(), parts[1].strip(), parts[2].strip().split(" ")[0]
        total += parse_size(reclaimable) if kind.lower().startswith("build") else parse_size(size)
    return total


def check(config: dict) -> tuple:
    rows, over = [], []
    for item in config["items"]:
        used = docker_bytes() if item.get("docker") else folder_bytes(Path(os.path.expanduser(item["path"])))
        rows.append((item["name"], used / 1e9, item["budget_gb"]))
        if used / 1e9 > item["budget_gb"]:
            over.append(item["name"])
    free = shutil.disk_usage(os.path.expanduser(config.get("watch_path", "~"))).free / 1e9
    return rows, over, free


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(Path(__file__).with_name("disk_budget.json")))
    ap.add_argument("--min-free-gb", type=float, default=None, help="override the config value")
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    min_free = args.min_free_gb if args.min_free_gb is not None else config["min_free_gb"]

    rows, over, free = check(config)
    print(f"{'item':<38}{'used GB':>9}{'budget GB':>11}")
    for name, used, budget in rows:
        flag = "  <-- over budget" if used > budget else ""
        used_txt = "    n/a" if used != used else f"{used:9.1f}"  # NaN check (docker not reachable)
        print(f"{name:<38}{used_txt:>9}{budget:>11.0f}{flag}")
    total_used = sum(u for _, u, _ in rows if u == u)
    total_budget = sum(b for _, _, b in rows)
    print(f"{'TOTAL':<38}{total_used:>9.1f}{total_budget:>11.0f}")
    print(f"\nFree space: {free:.1f} GB (minimum {min_free:.0f} GB)")
    if over:
        print(f"WARNING: over budget: {', '.join(over)}")
    if free < min_free:
        print("FAIL: free space below minimum. Delete or archive data before running data jobs.")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
