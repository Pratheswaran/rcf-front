#!/usr/bin/env python3
"""CARLA simulation driver (ADR-0016): ego vehicle with the nuScenes front-sensor layout, synchronous
ticking, a lane-following controller, and the vehicle signals the production ego_motion node expects,
all stamped with simulation time.

Runs inside the dev container (rclpy + carla). CARLA publishes camera and radar itself (native ROS 2).
This driver publishes:
  /vehicle/wheel_speeds  sensor_msgs/JointState  velocity = [fl, fr, rl, rr] rpm (no-slip kinematics)
  /vehicle/steering      sensor_msgs/JointState  position[0] = steering-wheel angle (rad, + = left)
  /vehicle/imu           sensor_msgs/Imu         angular velocity (rad/s), specific force incl. gravity
  /vehicle/twist         geometry_msgs/TwistStamped  rear-axle velocity + yaw rate (ideal = ground truth)
  /tf_static             base_link -> cam_front (optical axes), base_link -> radar_front
CARLA is left-handed (y to the right): vectors -> (x, -y, z), angular velocity -> (-wx, wy, -wz),
steering angle sign flipped. base_link = rear-axle centre on the ground, as in nuScenes.

Driving: own controller by default (pure pursuit on the lane centre, steering-rate limited like an
electric power steering, PI speed control). CARLA's autopilot (--autopilot) pulses the steering by up to
45 deg of steering-wheel angle per 0.05 s tick, which no real driver or steering system does.
"""
import argparse
import json
import math
import pathlib
import statistics
import time

import carla
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose, PoseArray, TransformStamped, TwistStamped
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Imu, JointState
from tf2_msgs.msg import TFMessage

CAM_XYZ = (1.701, 0.016, 1.511)   # nuScenes CAM_FRONT, m from base_link (ROS axes)
RADAR_XYZ = (3.412, 0.0, 0.50)    # nuScenes RADAR_FRONT
RADAR_YAW_DEG = 0.2
CAM_FOV_DEG = 64.56
RADAR_TICK = 0.1
STEERING_RATIO = 15.0
STEER_RATE_SW_DEG_S = 360.0       # steering-wheel rate limit of the controller
G = 9.81
WHEELS = ("fl", "fr", "rl", "rr")


def ros_time(t):
    sec = int(math.floor(t))
    ns = int(round((t - sec) * 1e9))
    if ns >= 1_000_000_000:
        sec, ns = sec + 1, ns - 1_000_000_000
    return Time(sec=sec, nanosec=ns)


def to_local(inv, xyz, w=1.0):
    return (np.array(inv) @ np.array([xyz[0], xyz[1], xyz[2], w]))[:3]


def vec(v):
    return (v.x, v.y, v.z)


def to_ros(v):
    return np.array([v[0], -v[1], v[2]])


def quat(R):
    """Rotation matrix -> quaternion (x, y, z, w)."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return x, y, z, w


def static_tf(child, xyz, q):
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = "base_link", child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
    (t.transform.rotation.x, t.transform.rotation.y,
     t.transform.rotation.z, t.transform.rotation.w) = q
    return t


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


def straightest_spawn(cmap, spawns, ahead_m=300.0, step=5.0):
    """Index of the spawn point with the least heading change over the next `ahead_m` of lane."""
    best, best_cost = 0, float("inf")
    for i, sp in enumerate(spawns):
        wp = cmap.get_waypoint(sp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None or wp.is_junction:
            continue
        cost, yaw, ok = 0.0, wp.transform.rotation.yaw, True
        for _ in range(int(ahead_m / step)):
            nxt = wp.next(step)
            if not nxt:
                ok = False
                break
            wp = nxt[0]
            d = (wp.transform.rotation.yaw - yaw + 180) % 360 - 180
            cost += abs(d) + (5.0 if wp.is_junction else 0.0)
            yaw = wp.transform.rotation.yaw
        if ok and cost < best_cost:
            best, best_cost = i, cost
    return best, best_cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="Town04")
    ap.add_argument("--vehicle", default="vehicle.lincoln.mkz_2020")
    ap.add_argument("--spawn-index", type=int, default=-1, help="-1 = straightest road ahead")
    ap.add_argument("--speed", type=float, default=15.0, help="target speed of the own controller (m/s)")
    ap.add_argument("--autopilot", action="store_true", help="use CARLA's traffic-manager autopilot instead")
    ap.add_argument("--traffic", type=int, default=0, help="vehicles in the neighbouring same-direction lanes")
    ap.add_argument("--traffic-speed", type=float, default=10.0, help="traffic target speed (m/s)")
    ap.add_argument("--realtime", action="store_true", help="pace the simulation to wall-clock time")
    ap.add_argument("--duration", type=float, default=60.0, help="simulated seconds of driving")
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--out", default="outputs/carla/sim_driver.json")
    ap.add_argument("--params-out", default="outputs/carla/ego_motion_carla.yaml")
    a = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("carla_sim_driver")
    qos = QoSProfile(depth=50)
    pub_w = node.create_publisher(JointState, "/vehicle/wheel_speeds", qos)
    pub_s = node.create_publisher(JointState, "/vehicle/steering", qos)
    pub_i = node.create_publisher(Imu, "/vehicle/imu", qos)
    pub_t = node.create_publisher(TwistStamped, "/vehicle/twist", qos)
    pub_gt = node.create_publisher(PoseArray, "/sim/gt_vehicles", qos)
    pub_tf = node.create_publisher(TFMessage, "/tf_static", QoSProfile(
        depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
    cam_stamps = []
    node.create_subscription(CameraInfo, "/carla/ego/front_camera/camera_info",
                             lambda m: cam_stamps.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9),
                             qos_profile_sensor_data)

    client = connect()
    world = client.get_world()
    if not world.get_map().name.endswith("/" + a.map):
        world = client.load_world(a.map)
    original = world.get_settings()
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, a.dt
    world.apply_settings(s)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    cmap = world.get_map()
    bl = world.get_blueprint_library()
    actors, collisions = [], []
    rep = {"map": a.map, "vehicle": a.vehicle, "dt": a.dt,
           "controller": "autopilot" if a.autopilot else f"own (pure pursuit, {a.speed} m/s)"}
    try:
        spawns = cmap.get_spawn_points()
        idx, cost = (a.spawn_index, None) if a.spawn_index >= 0 else straightest_spawn(cmap, spawns)
        rep["spawn"] = {"index": idx, "heading_change_next_300m_deg": None if cost is None else round(cost, 1)}
        vbp = bl.find(a.vehicle)
        set_attrs(vbp, role_name="hero", ros_name="ego")
        ego = world.spawn_actor(vbp, spawns[idx])
        actors.append(ego)
        for _ in range(40):            # let the car drop onto the road and the suspension settle (2 s)
            world.tick()
        client.set_timeout(20)

        # vehicle geometry from the physics model (CARLA-local axes, metres), measured after settling
        tr = ego.get_transform()
        inv = tr.get_inverse_matrix()
        pc = ego.get_physics_control()
        raw = [vec(w.position) for w in pc.wheels]
        dist = max(math.dist(p, vec(tr.location)) for p in raw)
        scale = 0.01 if dist > 20 else 1.0   # wheel positions are reported in cm in UE4 builds
        wl = [to_local(inv, [c * scale for c in p]) for p in raw]
        radius = [w.radius / 100 if w.radius > 2 else w.radius for w in pc.wheels]
        max_steer = math.radians(pc.wheels[0].max_steer_angle)
        rear, front = (wl[2] + wl[3]) / 2, (wl[0] + wl[1]) / 2
        bb = ego.bounding_box
        ground_z = bb.location.z - bb.extent.z
        base = np.array([rear[0], rear[1], ground_z])        # base_link in CARLA-local axes
        probe = tr.transform(carla.Location(x=float(rear[0]), y=float(rear[1]), z=float(rear[2]) + 1.0))
        lp = world.ground_projection(probe, 5.0)
        road_z = float(to_local(inv, vec(lp.location))[2]) if lp is not None else None
        wheelbase = float(front[0] - rear[0])
        rep["geometry"] = {
            "wheelbase_m": round(wheelbase, 3), "track_rear_m": round(float(abs(wl[3][1] - wl[2][1])), 3),
            "wheel_radius_m": [round(r, 4) for r in radius], "max_steer_deg": round(math.degrees(max_steer), 1),
            "rear_axle_from_origin_m": [round(float(c), 3) for c in rear],
            "ground_z_from_origin_m": round(float(ground_z), 3),
            "wheel_centre_minus_radius_m": round(float(rear[2] - ground_z - radius[2]), 3),
            "wheel_position_units": "cm" if scale == 0.01 else "m",
            "road_z_below_rear_axle_from_origin_m": None if road_z is None else round(road_z, 3)}

        def carla_tf(xyz, yaw_deg=0.0):
            return carla.Transform(carla.Location(x=float(base[0] + xyz[0]), y=float(base[1] - xyz[1]),
                                                  z=float(base[2] + xyz[2])), carla.Rotation(yaw=-yaw_deg))

        cbp = bl.find("sensor.camera.rgb")
        set_attrs(cbp, image_size_x=1600, image_size_y=900, fov=CAM_FOV_DEG, sensor_tick=0.1,
                  ros_name="front_camera", role_name="front_camera")
        cam = world.spawn_actor(cbp, carla_tf(CAM_XYZ), attach_to=ego)
        rbp = bl.find("sensor.other.radar")
        set_attrs(rbp, horizontal_fov=64, vertical_fov=10, range=70, points_per_second=4000,
                  sensor_tick=RADAR_TICK, ros_name="front_radar", role_name="front_radar")
        radar = world.spawn_actor(rbp, carla_tf(RADAR_XYZ, RADAR_YAW_DEG), attach_to=ego)
        col = world.spawn_actor(bl.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        actors += [cam, radar, col]
        def on_collision(e):   # runs in a CARLA thread: never let an exception escape (it aborts the process)
            try:
                other = e.other_actor.type_id if e.other_actor is not None else 'unknown'
            except RuntimeError:
                other = 'destroyed actor'
            try:
                imp = math.sqrt(e.normal_impulse.x ** 2 + e.normal_impulse.y ** 2 + e.normal_impulse.z ** 2)
                collisions.append((e.timestamp, other, imp))
            except RuntimeError:
                pass

        col.listen(on_collision)
        cam.enable_for_ros()
        radar.enable_for_ros()

        R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # columns: camera x, y, z in base_link
        yaw = math.radians(RADAR_YAW_DEG)
        R_rad = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        pub_tf.publish(TFMessage(transforms=[static_tf("cam_front", CAM_XYZ, quat(R_opt)),
                                             static_tf("radar_front", RADAR_XYZ, quat(R_rad))]))

        traffic = []
        if a.traffic > 0:
            ego_wp = cmap.get_waypoint(ego.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
            lanes = [ln for ln in (ego_wp.get_left_lane(), ego_wp.get_right_lane())
                     if ln is not None and ln.lane_type == carla.LaneType.Driving and ln.lane_id * ego_wp.lane_id > 0]
            vbps = sorted((b for b in bl.filter('vehicle.*') if int(b.get_attribute('number_of_wheels')) == 4),
                          key=lambda b: b.id)
            for dist in np.arange(25.0, 25.0 + 30.0 * a.traffic, 30.0):
                for lane in lanes:
                    if len(traffic) >= a.traffic:
                        break
                    nxt = lane.next(float(dist))
                    if not nxt:
                        continue
                    tsp = nxt[0].transform
                    tsp.location.z += 0.5
                    tbp = vbps[len(traffic) * 7 % len(vbps)]
                    set_attrs(tbp, role_name='traffic')
                    act = world.try_spawn_actor(tbp, tsp)
                    if act is None:
                        continue
                    act.set_autopilot(True, tm.get_port())
                    tm.auto_lane_change(act, False)
                    try:
                        tm.set_desired_speed(act, a.traffic_speed * 3.6)
                    except AttributeError:
                        pass
                    traffic.append(act)
            actors += traffic
        rep['traffic'] = {'requested': a.traffic, 'spawned': len(traffic), 'speed_mps': a.traffic_speed,
                          'types': sorted({t.type_id for t in traffic}),
                          'half_length_m_median': round(float(np.median([t.bounding_box.extent.x for t in traffic])), 2)
                          if traffic else None}
        steer_rate = math.radians(STEER_RATE_SW_DEG_S / STEERING_RATIO) * a.dt / max_steer  # per tick, normalised
        ctl = {"steer": 0.0, "integ": 0.0}

        def control(v_fwd):
            trc = ego.get_transform()
            wp = cmap.get_waypoint(trc.location, project_to_road=True, lane_type=carla.LaneType.Driving)
            ld = max(8.0, 1.0 * v_fwd)
            nxt = wp.next(ld)
            tgt = (nxt[0] if nxt else wp).transform.location
            p = to_local(trc.get_inverse_matrix(), vec(tgt))           # CARLA-local, y to the right
            p[0] -= rear[0]                                            # pure pursuit from the rear axle
            alpha = math.atan2(p[1], p[0])
            delta = math.atan(2 * wheelbase * math.sin(alpha) / max(math.hypot(p[0], p[1]), 1e-3))
            cmd = max(-1.0, min(1.0, delta / max_steer))
            ctl["steer"] += max(-steer_rate, min(steer_rate, cmd - ctl["steer"]))
            err = a.speed - v_fwd
            ctl["integ"] = max(-20.0, min(20.0, ctl["integ"] + err * a.dt))
            u = 0.3 * err + 0.05 * ctl["integ"]
            ego.apply_control(carla.VehicleControl(throttle=float(max(0.0, min(0.8, u))),
                                                   brake=float(max(0.0, min(1.0, -u))) if err < -0.5 else 0.0,
                                                   steer=float(ctl["steer"])))

        if a.autopilot:
            ego.set_autopilot(True, tm.get_port())
        for _ in range(20):
            if not a.autopilot:
                control(0.0)
            world.tick()
            rclpy.spin_once(node, timeout_sec=0)
        print("DRIVING", flush=True)

        r_base = to_ros(base)
        r_wheels = [to_ros(p) for p in wl]
        locs = (carla.VehicleWheelLocation.FL_Wheel, carla.VehicleWheelLocation.FR_Wheel)
        snaps, speeds, yaw_rates, steer_road = [], [], [], []
        v_fwd = 0.0
        n = int(a.duration / a.dt)
        t0 = last = time.time()
        for i in range(n):
            if not a.autopilot:
                control(v_fwd)
            world.tick()
            t = world.get_snapshot().timestamp.elapsed_seconds
            snaps.append(t)
            st = ros_time(t)
            tr = ego.get_transform()
            inv = tr.get_inverse_matrix()
            v = to_ros(to_local(inv, vec(ego.get_velocity()), 0.0))
            wl_c = to_local(inv, vec(ego.get_angular_velocity()), 0.0)
            w = np.radians([-wl_c[0], wl_c[1], -wl_c[2]])
            acc = to_ros(to_local(inv, vec(ego.get_acceleration()), 0.0))

            def vel_at(r):
                return np.array([v[0] - w[2] * r[1], v[1] + w[2] * r[0]])

            delta = [-math.radians(ego.get_wheel_steer_angle(loc)) for loc in locs] + [0.0, 0.0]
            rpm = []
            for k in range(4):
                vw = vel_at(r_wheels[k])
                vlong = vw[0] * math.cos(delta[k]) + vw[1] * math.sin(delta[k])
                rpm.append(vlong / (2 * math.pi * radius[k]) * 60.0)
            vr = vel_at(r_base)
            v_fwd = float(vr[0])

            js = JointState()
            js.header.stamp, js.header.frame_id = st, "base_link"
            js.name, js.velocity = list(WHEELS), [float(x) for x in rpm]
            pub_w.publish(js)
            sm = JointState()
            sm.header.stamp, sm.header.frame_id = st, "base_link"
            sm.name, sm.position = ["steering_wheel"], [float(0.5 * (delta[0] + delta[1]) * STEERING_RATIO)]
            pub_s.publish(sm)
            im = Imu()
            im.header.stamp, im.header.frame_id = st, "base_link"
            im.orientation.w = 1.0
            im.orientation_covariance[0] = -1.0
            im.angular_velocity.x, im.angular_velocity.y, im.angular_velocity.z = map(float, w)
            im.linear_acceleration.x, im.linear_acceleration.y = float(acc[0]), float(acc[1])
            im.linear_acceleration.z = float(acc[2] + G)
            pub_i.publish(im)
            tw = TwistStamped()
            tw.header.stamp, tw.header.frame_id = st, "base_link"
            tw.twist.linear.x, tw.twist.linear.y, tw.twist.angular.z = float(vr[0]), float(vr[1]), float(w[2])
            pub_t.publish(tw)
            if traffic:
                pa = PoseArray()
                pa.header.stamp, pa.header.frame_id = st, 'base_link'
                for act in traffic:
                    c = act.get_transform().transform(act.bounding_box.location)
                    q = to_ros(to_local(inv, vec(c)) - base)
                    pose = Pose()
                    pose.position.x, pose.position.y, pose.position.z = map(float, q)
                    pa.poses.append(pose)
                pub_gt.publish(pa)
            rclpy.spin_once(node, timeout_sec=0)
            speeds.append(vr[0]); yaw_rates.append(w[2]); steer_road.append(0.5 * (delta[0] + delta[1]))
            if a.realtime:   # pace AFTER publishing, so the signals of a tick leave right after it
                lag = (i + 1) * a.dt - (time.time() - t0)
                if lag > 0:
                    time.sleep(lag)
            if time.time() - last >= 2.0:
                print(f"heartbeat tick {i} sim {t:.1f} s speed {vr[0]:.1f} m/s", flush=True)
                last = time.time()
        wall = time.time() - t0
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)
        snaps_a = np.array(snaps)
        offs = [float(c - snaps_a[np.argmin(np.abs(snaps_a - c))]) for c in cam_stamps
                if snaps_a[0] <= c <= snaps_a[-1] + a.dt]
        sw_steps = np.abs(np.diff(np.degrees(steer_road))) * STEERING_RATIO
        rep.update({
            "ticks": n, "sim_s": round(n * a.dt, 2), "wall_s": round(wall, 2),
            "real_time_factor": round(n * a.dt / wall, 2),
            "speed_mps": {"mean": round(statistics.mean(speeds), 2), "max": round(max(speeds), 2),
                          "last_half_mean": round(statistics.mean(speeds[n // 2:]), 2)},
            "yaw_rate_rad_s_abs_max": round(max(abs(x) for x in yaw_rates), 3),
            "road_wheel_angle_deg_abs_max": round(math.degrees(max(abs(x) for x in steer_road)), 2),
            "steering_wheel_step_deg_per_tick_max": round(float(sw_steps.max()), 2),
            "collisions": [{"t_s": round(c[0] - snaps[0], 2), "with": c[1], "impulse": round(c[2], 1)}
                           for c in collisions[:20]],
            "collision_count": len(collisions),
            "time_base_check": {
                "camera_info_received": len(cam_stamps), "compared": len(offs),
                "offset_to_nearest_tick_s_median": round(statistics.median(offs), 6) if offs else None,
                "offset_abs_max_s": round(max(abs(o) for o in offs), 6) if offs else None}})
    finally:
        for act in actors:              # stop every sensor before anything is destroyed
            if act.type_id.startswith("sensor.") and hasattr(act, "stop"):
                try:
                    act.stop()
                except RuntimeError:
                    pass
        for act in actors:              # release traffic from the traffic manager before destroying it
            if act.type_id.startswith("vehicle.") and act.attributes.get("role_name") == "traffic":
                try:
                    act.set_autopilot(False, tm.get_port())
                except RuntimeError:
                    pass
        try:
            world.tick()                # let the traffic manager drop them before they disappear
        except RuntimeError:
            pass
        tm.set_synchronous_mode(False)
        world.apply_settings(original)
        for act in reversed(actors):
            try:
                act.destroy()
            except RuntimeError:
                pass
        node.destroy_node()
        rclpy.shutdown()

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2))
    g = rep["geometry"]
    pathlib.Path(a.params_out).write_text(
        "# ego_motion calibration for the simulated vehicle, written by tools/carla/sim_driver.py\n"
        f"# vehicle {a.vehicle}; values from CARLA's physics model (ADR-0016 rule 7)\n"
        "/**:\n  ros__parameters:\n"
        f"    wheel_radius_m: {0.5 * (g['wheel_radius_m'][2] + g['wheel_radius_m'][3]):.4f}\n"
        f"    wheelbase_m: {g['wheelbase_m']:.3f}\n"
        f"    steering_ratio: {STEERING_RATIO}\n"
        "    steering_offset_rad: 0.0\n    wheel_delay_s: 0.0\n    imu_sign: 1.0\n")
    print(json.dumps(rep, indent=2), flush=True)
    print(f"saved {out} and {a.params_out}")


if __name__ == "__main__":
    main()
