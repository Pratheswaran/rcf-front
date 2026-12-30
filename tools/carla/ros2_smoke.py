#!/usr/bin/env python3
"""CARLA native ROS 2 smoke test: ego car with a front camera and radar on Town04, synchronous mode.

Prints "SENSORS UP" once the sensors publish, ticks the world for --duration simulated seconds,
and writes outputs/carla/ros2_smoke.json (tick rate, real-time factor, GPU memory and load).
"""
import argparse
import json
import pathlib
import statistics
import subprocess
import time

import carla


def gpu():
    out = subprocess.run("nvidia-smi --query-gpu=memory.used,utilization.gpu "
                         "--format=csv,noheader,nounits", shell=True,
                         capture_output=True, text=True).stdout
    m, u = (int(x) for x in out.splitlines()[0].split(","))
    return m, u


def set_attrs(bp, **kw):
    for k, v in kw.items():
        if bp.has_attribute(k):
            bp.set_attribute(k, str(v))


def connect(timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            c = carla.Client("localhost", 2000)
            c.set_timeout(10)
            c.get_world()
            c.set_timeout(120)
            return c
        except RuntimeError:
            time.sleep(3)
    raise SystemExit("CARLA did not answer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="Town04")
    ap.add_argument("--duration", type=float, default=90.0, help="simulated seconds")
    ap.add_argument("--dt", type=float, default=0.05, help="fixed time step (s)")
    ap.add_argument("--cam-width", type=int, default=1600)
    ap.add_argument("--cam-height", type=int, default=900)
    ap.add_argument("--out", default="outputs/carla/ros2_smoke.json")
    a = ap.parse_args()

    client = connect()
    world = client.get_world()
    if not world.get_map().name.endswith("/" + a.map):
        world = client.load_world(a.map)
    original = world.get_settings()
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = a.dt
    world.apply_settings(s)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)

    bl = world.get_blueprint_library()
    actors = []
    res = {"map": world.get_map().name, "dt": a.dt,
           "camera": f"{a.cam_width}x{a.cam_height}"}
    try:
        vbp = bl.find("vehicle.lincoln.mkz_2020")
        set_attrs(vbp, role_name="hero", ros_name="ego")
        ego = world.spawn_actor(vbp, world.get_map().get_spawn_points()[0])
        actors.append(ego)

        cbp = bl.find("sensor.camera.rgb")
        set_attrs(cbp, image_size_x=a.cam_width, image_size_y=a.cam_height, fov=64, sensor_tick=0.1,
                  ros_name="front_camera", role_name="front_camera")
        cam = world.spawn_actor(cbp, carla.Transform(carla.Location(x=1.5, z=1.6)),
                                attach_to=ego)
        actors.append(cam)

        rbp = bl.find("sensor.other.radar")
        set_attrs(rbp, horizontal_fov=64, vertical_fov=10, range=70,
                  points_per_second=4000, sensor_tick=0.1,
                  ros_name="front_radar", role_name="front_radar")
        radar = world.spawn_actor(rbp, carla.Transform(carla.Location(x=2.3, z=0.6)),
                                  attach_to=ego)
        actors.append(radar)

        ibp = bl.find("sensor.other.imu")
        set_attrs(ibp, ros_name="imu", role_name="imu")
        imu = world.spawn_actor(ibp, carla.Transform(), attach_to=ego)
        actors.append(imu)
        cam.enable_for_ros()
        radar.enable_for_ros()
        imu.enable_for_ros()
        ego.set_autopilot(True, 8000)
        for _ in range(20):
            world.tick()
        client.set_timeout(20)
        print("SENSORS UP", flush=True)

        n = int(a.duration / a.dt)
        mem, util = [], []
        t0 = time.time()
        last = t0
        for i in range(n):
            world.tick()
            if time.time() - last >= 1.0:
                print(f"heartbeat {time.strftime('%H:%M:%S')} tick {i}", flush=True)
                m, u = gpu()
                mem.append(m)
                util.append(u)
                last = time.time()
        wall = time.time() - t0
        v = ego.get_velocity()
        res.update({
            "ticks": n, "sim_s": n * a.dt, "wall_s": round(wall, 2),
            "tick_hz": round(n / wall, 1),
            "real_time_factor": round(n * a.dt / wall, 2),
            "gpu_mib_median": statistics.median(mem) if mem else None,
            "gpu_util_median": statistics.median(util) if util else None,
            "ego_speed_mps_end": round((v.x ** 2 + v.y ** 2 + v.z ** 2) ** 0.5, 1),
        })
    finally:
        tm.set_synchronous_mode(False)
        world.apply_settings(original)
        for act in reversed(actors):
            act.destroy()

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
