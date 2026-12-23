"""Print scene metadata: city, vehicle, date and the annotators' description.

Example (inside the dev container):
    python tools/data/scene_info.py --version v1.0-mini
"""
import argparse

from nuscenes.nuscenes import NuScenes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    args = ap.parse_args()
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    print(f"{'scene':<12}{'location':<26}{'vehicle':<9}{'date':<12}description")
    for s in nusc.scene:
        log = nusc.get("log", s["log_token"])
        print(f"{s['name']:<12}{log['location']:<26}{log['vehicle']:<9}{log['date_captured']:<12}{s['description']}")


if __name__ == "__main__":
    main()
