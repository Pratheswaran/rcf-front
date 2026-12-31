#!/usr/bin/env python3
"""CARLA simulation driver (ADR-0016..0019): ego vehicle with the nuScenes front-sensor layout, synchronous
ticking, a lane-following controller, the vehicle signals the production ego_motion node expects, traffic,
ground truth, and object-level AEB scenarios, all stamped with simulation time.

Runs inside the dev container (rclpy + carla; rcf_msgs when --objects-from-gt). CARLA publishes camera and
radar itself (native ROS 2). This driver publishes:
  /vehicle/wheel_speeds  sensor_msgs/JointState  velocity = [fl, fr, rl, rr] rpm (no-slip kinematics)
  /vehicle/steering      sensor_msgs/JointState  position[0] = steering-wheel angle (rad, + = left)
  /vehicle/imu           sensor_msgs/Imu         angular velocity (rad/s), specific force incl. gravity
  /vehicle/twist         geometry_msgs/TwistStamped  rear-axle velocity + yaw rate (ideal = ground truth)
  /sim/gt_vehicles       geometry_msgs/PoseArray  other vehicles' box centres in base_link
  /perception/objects    rcf_msgs/DetectedObjectArray  (only --objects-from-gt: object-level SIL, ADR-0019)
  /tf_static             base_link -> cam_front (optical axes), base_link -> radar_front
and applies /aeb/command (rcf_msgs/AebCommand) as brake: requested deceleration -> brake pedal (feed-forward +
correction on the measured deceleration). After the AEB has braked, the driver model never presses the
throttle again and holds the car at standstill (FMVSS 127 tests: no driver input); whether the AEB itself
released early is logged.
CARLA is left-handed (y to the right): vectors -> (x, -y, z), angular velocity -> (-wx, wy, -wz),
steering angle sign flipped. base_link = rear-axle centre on the ground, as in nuScenes.
Driving: own controller by default (pure pursuit, 360 deg/s steering-wheel rate limit, PI speed control).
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
STEER_RATE_SW_DEG_S = 360.0
G = 9.81
WHEELS = ("fl", "fr", "rl", "rr")
STATE_NAMES = {0: "OFF", 1: "STANDBY", 2: "FCW", 3: "PARTIAL_BRAKE", 4: "FULL_BRAKE"}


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


class BrakeActuator:
    """AEB requested deceleration -> CARLA brake pedal; latches 'AEB has braked' for the driver model."""

    def __init__(self, a_max=9.0):
        self.a_req, self.state, self.ttc, self.cmd_t = 0.0, 0, float("inf"), None
        self.integ, self.a_max, self.engaged, self.last_brake = 0.0, a_max, False, 0.0

    def on_cmd(self, m):
        self.a_req = float(m.requested_deceleration)
        self.state, self.ttc = int(m.state), float(m.time_to_collision)
        self.cmd_t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.a_req > 0:
            self.engaged = True

    def brake(self, a_meas, v, dt):
        if v < 0.3 and self.engaged:
            return 1.0                                  # standstill hold
        if self.a_req <= 0:
            self.integ = 0.0
            return 0.0
        self.integ = max(-0.3, min(0.3, self.integ + 0.5 * (self.a_req - a_meas) * dt))
        self.last_brake = max(0.0, min(1.0, self.a_req / self.a_max + self.integ))
        return self.last_brake


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="Town04")
    ap.add_argument("--vehicle", default="vehicle.lincoln.mkz_2020")
    ap.add_argument("--spawn-index", type=int, default=-1, help="-1 = straightest road ahead")
    ap.add_argument("--speed", type=float, default=15.0, help="target speed of the own controller (m/s)")
    ap.add_argument("--autopilot", action="store_true", help="use CARLA's traffic-manager autopilot instead")
    ap.add_argument("--traffic", type=int, default=0, help="vehicles in the neighbouring same-direction lanes")
    ap.add_argument("--traffic-speed", type=float, default=10.0, help="traffic target speed (m/s)")
    ap.add_argument("--scenario", choices=("drive", "stopped_lead", "brake_map", "pass_through", "adjacent_slow"),
                    default="drive")
    ap.add_argument("--fa-offset", type=float, default=3.05,
                    help="pass_through: lateral offset of each parked car from the lane centre (m)")
    ap.add_argument("--adjacent-speed", type=float, default=8.33, help="adjacent_slow: speed of the other car (m/s)")
    ap.add_argument("--lead-distance", type=float, default=150.0, help="stopped_lead: lane distance ahead (m)")
    ap.add_argument("--lead-vehicle", default="vehicle.tesla.model3")
    ap.add_argument("--objects-from-gt", action="store_true", help="publish ground truth as /perception/objects")
    ap.add_argument("--obj-pos-sigma", type=float, default=0.3, help="covariance given to GT objects (m)")
    ap.add_argument("--obj-vel-sigma", type=float, default=0.5, help="covariance given to GT objects (m/s)")
    ap.add_argument("--no-sensors", action="store_true", help="do not spawn camera and radar")
    ap.add_argument("--chase-cam", default=None,
                    help="directory: save a 10 Hz chase-camera view (JPEG + index.json with sim times) for videos")
    ap.add_argument("--brake-model", choices=("lag", "carla"), default="lag",
                    help="AEB braking: first-order lag model (ADR-0020) or CARLA's brake pedal physics")
    ap.add_argument("--brake-tau", type=float, default=0.2, help="brake build-up time constant (s)")
    ap.add_argument("--brake-max", type=float, default=9.5, help="maximum deceleration (m/s^2)")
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
    act_brake = BrakeActuator()
    pub_obj = None
    if a.objects_from_gt or a.scenario != "drive":
        from rcf_msgs.msg import AebCommand, DetectedObject, DetectedObjectArray
        node.create_subscription(AebCommand, "/aeb/command", act_brake.on_cmd, QoSProfile(depth=10))
        if a.objects_from_gt:
            pub_obj = node.create_publisher(DetectedObjectArray, "/perception/objects", QoSProfile(depth=10))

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
    actors, collisions, chase_frames = [], [], []
    rep = {"map": a.map, "vehicle": a.vehicle, "dt": a.dt, "scenario": a.scenario,
           "controller": "autopilot" if a.autopilot else f"own (pure pursuit, {a.speed} m/s)",
           "objects_from_gt": a.objects_from_gt}
    timeline = []
    try:
        spawns = cmap.get_spawn_points()
        idx, cost = (a.spawn_index, None) if a.spawn_index >= 0 else straightest_spawn(cmap, spawns)
        rep["spawn"] = {"index": idx, "heading_change_next_300m_deg": None if cost is None else round(cost, 1)}
        vbp = bl.find(a.vehicle)
        set_attrs(vbp, role_name="hero", ros_name="ego")
        ego = world.spawn_actor(vbp, spawns[idx])
        actors.append(ego)

        lead = None
        if a.scenario == "stopped_lead":
            wp0 = cmap.get_waypoint(spawns[idx].location, project_to_road=True, lane_type=carla.LaneType.Driving)
            ltf = wp0.next(a.lead_distance)[0].transform
            ltf.location.z += 0.3
            lbp = bl.find(a.lead_vehicle)
            set_attrs(lbp, role_name="lead")
            lead = world.spawn_actor(lbp, ltf)
            lead.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            actors.append(lead)

        fa_objects = []                # false-activation scenarios (FMVSS 127 S9 style): objects outside the path
        if a.scenario in ("pass_through", "adjacent_slow"):
            wp0 = cmap.get_waypoint(spawns[idx].location, project_to_road=True, lane_type=carla.LaneType.Driving)
            wpa = wp0.next(a.lead_distance)[0]
            if a.scenario == "pass_through":
                btf = wpa.transform
                rv = btf.get_right_vector()
                for side in (-1.0, 1.0):
                    tf = carla.Transform(carla.Location(x=btf.location.x + side * a.fa_offset * rv.x,
                                                        y=btf.location.y + side * a.fa_offset * rv.y,
                                                        z=btf.location.z + 0.3), btf.rotation)
                    fbp = bl.find(a.lead_vehicle)
                    set_attrs(fbp, role_name="lead")
                    act = world.try_spawn_actor(fbp, tf)
                    if act is not None:
                        act.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
                        fa_objects.append(act)
                rep["pass_through"] = {"spawned": len(fa_objects), "lateral_offset_m": a.fa_offset}
            else:
                lanes = [ln for ln in (wpa.get_left_lane(), wpa.get_right_lane())
                         if ln is not None and ln.lane_type == carla.LaneType.Driving and ln.lane_id * wpa.lane_id > 0]
                if lanes:
                    tf = lanes[0].transform
                    tf.location.z += 0.3
                    fbp = bl.find(a.lead_vehicle)
                    set_attrs(fbp, role_name="traffic")
                    act = world.try_spawn_actor(fbp, tf)
                    if act is not None:
                        act.set_autopilot(True, tm.get_port())
                        tm.auto_lane_change(act, False)
                        try:
                            tm.set_desired_speed(act, a.adjacent_speed * 3.6)
                        except AttributeError:
                            pass
                        fa_objects.append(act)
                rep["adjacent_slow"] = {"spawned": len(fa_objects), "speed_mps": a.adjacent_speed,
                                        "lanes_available": len(lanes)}
            actors += fa_objects

        for _ in range(40):            # let the cars drop onto the road and the suspension settle (2 s)
            world.tick()
        client.set_timeout(20)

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
        front_bumper = float(bb.location.x + bb.extent.x - rear[0])
        probe = tr.transform(carla.Location(x=float(rear[0]), y=float(rear[1]), z=float(rear[2]) + 1.0))
        lp = world.ground_projection(probe, 5.0)
        road_z = float(to_local(inv, vec(lp.location))[2]) if lp is not None else None
        wheelbase = float(front[0] - rear[0])
        rep["geometry"] = {
            "wheelbase_m": round(wheelbase, 3), "track_rear_m": round(float(abs(wl[3][1] - wl[2][1])), 3),
            "wheel_radius_m": [round(r, 4) for r in radius], "max_steer_deg": round(math.degrees(max_steer), 1),
            "rear_axle_from_origin_m": [round(float(c), 3) for c in rear],
            "front_bumper_from_base_m": round(front_bumper, 3),
            "ground_z_from_origin_m": round(float(ground_z), 3),
            "wheel_centre_minus_radius_m": round(float(rear[2] - ground_z - radius[2]), 3),
            "wheel_position_units": "cm" if scale == 0.01 else "m",
            "road_z_below_rear_axle_from_origin_m": None if road_z is None else round(road_z, 3)}

        def carla_tf(xyz, yaw_deg=0.0):
            return carla.Transform(carla.Location(x=float(base[0] + xyz[0]), y=float(base[1] - xyz[1]),
                                                  z=float(base[2] + xyz[2])), carla.Rotation(yaw=-yaw_deg))

        if not a.no_sensors:
            cbp = bl.find("sensor.camera.rgb")
            set_attrs(cbp, image_size_x=1600, image_size_y=900, fov=CAM_FOV_DEG, sensor_tick=0.1,
                      ros_name="front_camera", role_name="front_camera")
            cam = world.spawn_actor(cbp, carla_tf(CAM_XYZ), attach_to=ego)
            rbp = bl.find("sensor.other.radar")
            set_attrs(rbp, horizontal_fov=64, vertical_fov=10, range=70, points_per_second=4000,
                      sensor_tick=RADAR_TICK, ros_name="front_radar", role_name="front_radar")
            radar = world.spawn_actor(rbp, carla_tf(RADAR_XYZ, RADAR_YAW_DEG), attach_to=ego)
            actors += [cam, radar]
            cam.enable_for_ros()
            radar.enable_for_ros()
        col = world.spawn_actor(bl.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        actors.append(col)

        def on_collision(e):   # runs in a CARLA thread: never let an exception escape (it aborts the process)
            try:
                other = e.other_actor.type_id if e.other_actor is not None else "unknown"
            except RuntimeError:
                other = "destroyed actor"
            try:
                imp = math.sqrt(e.normal_impulse.x ** 2 + e.normal_impulse.y ** 2 + e.normal_impulse.z ** 2)
                v = ego.get_velocity()
                collisions.append((e.timestamp, other, imp, math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)))
            except RuntimeError:
                pass

        col.listen(on_collision)

        if a.chase_cam:   # presentation only: a view from behind the ego car, not used by any check
            cdir = pathlib.Path(a.chase_cam)
            cdir.mkdir(parents=True, exist_ok=True)
            chbp = bl.find("sensor.camera.rgb")
            set_attrs(chbp, image_size_x=960, image_size_y=540, fov=90, sensor_tick=0.1)
            chase = world.spawn_actor(chbp, carla.Transform(carla.Location(x=-7.0, z=3.0), carla.Rotation(pitch=-12.0)),
                                      attach_to=ego)
            actors.append(chase)

            def on_chase(img):   # runs in a CARLA thread: never let an exception escape
                try:
                    name = f"{img.frame:06d}.jpg"
                    img.save_to_disk(str(cdir / name))
                    chase_frames.append({"frame": int(img.frame), "t": float(img.timestamp), "file": name})
                except Exception:   # noqa: BLE001
                    pass

            chase.listen(on_chase)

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
            vbps = sorted((b for b in bl.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4),
                          key=lambda b: b.id)
            for d_ahead in np.arange(25.0, 25.0 + 30.0 * a.traffic, 30.0):
                for lane in lanes:
                    if len(traffic) >= a.traffic:
                        break
                    nxt = lane.next(float(d_ahead))
                    if not nxt:
                        continue
                    tsp = nxt[0].transform
                    tsp.location.z += 0.5
                    tbp = vbps[len(traffic) * 7 % len(vbps)]
                    set_attrs(tbp, role_name="traffic")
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
        rep["traffic"] = {"requested": a.traffic, "spawned": len(traffic), "speed_mps": a.traffic_speed,
                          "types": sorted({t.type_id for t in traffic}),
                          "half_length_m_median": round(float(np.median([t.bounding_box.extent.x for t in traffic])), 2)
                          if traffic else None}
        others = traffic + ([lead] if lead is not None else []) + fa_objects

        steer_rate = math.radians(STEER_RATE_SW_DEG_S / STEERING_RATIO) * a.dt / max_steer
        ctl = {"steer": 0.0, "integ": 0.0}
        bmodel = {"a": 0.0, "v": None}
        fa_state = {"fcw_ticks": 0}
        PEDALS = (0.2, 0.4, 0.6, 0.8, 1.0)
        bm = {"phase": "cruise", "i": 0, "pedal": PEDALS[0], "steady": 0.0, "vmax": 0.0, "hold": 0.0,
              "cycle": None, "cycles": []}

        def control(v_fwd, a_meas):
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
            if a.scenario == "brake_map" and bm["phase"] in ("brake", "hold"):
                pedal = bm["pedal"] if bm["phase"] == "brake" else 1.0
                ego.apply_control(carla.VehicleControl(throttle=0.0, brake=float(pedal), steer=float(ctl["steer"])))
                return pedal
            if act_brake.engaged:                                      # AEB has braked: driver stays off the throttle
                if a.brake_model == "carla":
                    brake = act_brake.brake(a_meas, v_fwd, a.dt)
                    ego.apply_control(carla.VehicleControl(throttle=0.0, brake=float(brake), steer=float(ctl["steer"])))
                    return brake
                # ADR-0020: deceleration follows the request with a first-order lag, capped at brake_max;
                # the speed is set directly (CARLA's brake physics reach 20-27 m/s2 below 5 m/s, measured)
                # the model keeps its OWN speed: CARLA's physics may add slowing within a tick (engine braking,
                # gear changes), which must not accumulate (first version leaked: 2.2 m/s2 median error)
                if bmodel["v"] is None:
                    bmodel["v"] = v_fwd
                target = 0.0 if bmodel["v"] < 0.3 else min(act_brake.a_req, a.brake_max)
                bmodel["a"] += (target - bmodel["a"]) * min(1.0, a.dt / a.brake_tau)
                bmodel["v"] = 0.0 if bmodel["v"] < 0.3 else max(0.0, bmodel["v"] - bmodel["a"] * a.dt)
                v_new = bmodel["v"]
                fv = trc.get_forward_vector()
                ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=float(ctl["steer"]),
                                                       hand_brake=v_new == 0.0))
                ego.set_target_velocity(carla.Vector3D(x=fv.x * v_new, y=fv.y * v_new, z=fv.z * v_new))
                return bmodel["a"] / a.brake_max
            if a.scenario in ("pass_through", "adjacent_slow"):
                if act_brake.state >= 2:
                    fa_state["fcw_ticks"] += 1
                if fa_state["fcw_ticks"] * a.dt >= 0.5:   # FMVSS 127 S9: accelerator released within 500 ms of an FCW
                    ego.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=float(ctl["steer"])))
                    return 0.0
            err = a.speed - v_fwd
            if abs(err) < 2.0:      # conditional integration: no wind-up while accelerating (overshoot fix)
                ctl["integ"] = max(-20.0, min(20.0, ctl["integ"] + err * a.dt))
            u = 0.3 * err + 0.10 * ctl["integ"]
            brake = max(0.0, min(1.0, -u)) if err < -0.5 else 0.0
            ego.apply_control(carla.VehicleControl(throttle=float(max(0.0, min(0.8, u))), brake=float(brake),
                                                   steer=float(ctl["steer"])))
            return brake

        if a.autopilot:
            ego.set_autopilot(True, tm.get_port())
        for _ in range(20):
            if not a.autopilot:
                control(0.0, 0.0)
            world.tick()
            rclpy.spin_once(node, timeout_sec=0)
        print("DRIVING", flush=True)

        r_base = to_ros(base)
        r_wheels = [to_ros(p) for p in wl]
        locs = (carla.VehicleWheelLocation.FL_Wheel, carla.VehicleWheelLocation.FR_Wheel)
        snaps, speeds, yaw_rates, steer_road = [], [], [], []
        v_fwd, a_meas, brake_cmd = 0.0, 0.0, 0.0
        cmd_seen = set()
        n = int(a.duration / a.dt)
        t0 = last = time.time()
        stopped_since = None
        for i in range(n):
            if not a.autopilot:
                brake_cmd = control(v_fwd, a_meas)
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
            a_meas = float(-acc[0])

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
            if a.scenario == "brake_map":
                if bm["phase"] == "cruise":
                    bm["vmax"] = max(bm["vmax"], v_fwd)
                    bm["steady"] = bm["steady"] + a.dt if abs(v_fwd - a.speed) < 0.3 else 0.0
                    if bm["steady"] >= 3.0:
                        bm["phase"] = "brake"
                        bm["cycle"] = {"pedal": bm["pedal"], "v0": v_fwd, "overshoot": bm["vmax"] - a.speed,
                                       "samples": []}
                elif bm["phase"] == "brake":
                    bm["cycle"]["samples"].append((round(v_fwd, 4), round(a_meas, 4)))
                    if v_fwd < 0.05:
                        bm["cycles"].append(bm["cycle"])
                        bm["phase"], bm["hold"] = "hold", 0.0
                elif bm["phase"] == "hold":
                    bm["hold"] += a.dt
                    if bm["hold"] >= 1.0:
                        if bm["i"] + 1 >= len(PEDALS):
                            break
                        bm["i"] += 1
                        bm["pedal"], bm["phase"], bm["steady"], bm["vmax"] = PEDALS[bm["i"]], "cruise", 0.0, 0.0
                        ctl["integ"] = 0.0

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

            gap = None
            obj_x_min = None
            if others:
                pa = PoseArray()
                pa.header.stamp, pa.header.frame_id = st, "base_link"
                objs = []
                for act in others:
                    atr = act.get_transform()
                    c = atr.transform(act.bounding_box.location)
                    q = to_ros(to_local(inv, vec(c)) - base)
                    pose = Pose()
                    pose.position.x, pose.position.y, pose.position.z = map(float, q)
                    pa.poses.append(pose)
                    vo = to_ros(to_local(inv, vec(act.get_velocity()), 0.0))
                    yaw_rel = -math.radians((atr.rotation.yaw - tr.rotation.yaw + 180) % 360 - 180)
                    e = act.bounding_box.extent
                    objs.append((q, vo, yaw_rel, (2 * e.x, 2 * e.y, 2 * e.z)))
                    if act is lead:
                        gap = float(q[0] - e.x - front_bumper)
                pub_gt.publish(pa)
                obj_x_min = float(min(o[0][0] for o in objs))
                if pub_obj is not None and i % 2 == 0:            # 10 Hz, like the camera
                    arr = DetectedObjectArray()
                    arr.header.stamp, arr.header.frame_id = st, "base_link"
                    for q, vo, yaw_rel, size in objs:
                        o = DetectedObject()
                        o.classification, o.score = DetectedObject.CAR, 0.95
                        o.position.x, o.position.y, o.position.z = map(float, q)
                        o.yaw = float(yaw_rel)
                        o.size.x, o.size.y, o.size.z = map(float, size)
                        o.velocity.x, o.velocity.y = float(vo[0]), float(vo[1])
                        ps, vs = a.obj_pos_sigma ** 2, a.obj_vel_sigma ** 2
                        o.position_covariance = [ps, 0.0, 0.0, ps]
                        o.velocity_covariance = [vs, 0.0, 0.0, vs]
                        arr.objects.append(o)
                    pub_obj.publish(arr)

            rclpy.spin_once(node, timeout_sec=0)
            if act_brake.cmd_t is not None and act_brake.cmd_t not in cmd_seen:
                cmd_seen.add(act_brake.cmd_t)
                timeline_cmd_delay = t - act_brake.cmd_t
            else:
                timeline_cmd_delay = None
            timeline.append({"t": round(t, 3), "v": round(v_fwd, 3), "gap": None if gap is None else round(gap, 3),
                             "obj_x_min": None if obj_x_min is None else round(obj_x_min, 2),
                             "objs_xy": [[round(float(o[0][0]), 2), round(float(o[0][1]), 2)] for o in objs]
                             if (others and a.scenario in ("pass_through", "adjacent_slow")) else None,
                             "yaw_rate": round(float(w[2]), 4),
                             "state": act_brake.state, "a_req": round(act_brake.a_req, 2),
                             "a_meas": round(a_meas, 2), "a_model": round(bmodel["a"], 2),
                             "v_model": None if bmodel["v"] is None else round(bmodel["v"], 3),
                             "brake": round(brake_cmd, 3), "ttc": act_brake.ttc,
                             "cmd_delay": None if timeline_cmd_delay is None else round(timeline_cmd_delay, 3)})
            speeds.append(vr[0]); yaw_rates.append(w[2]); steer_road.append(0.5 * (delta[0] + delta[1]))
            if a.realtime:   # pace AFTER publishing, so the signals of a tick leave right after it
                lag = (i + 1) * a.dt - (time.time() - t0)
                if lag > 0:
                    time.sleep(lag)
            if time.time() - last >= 2.0:
                print(f"heartbeat tick {i} sim {t:.1f} s speed {vr[0]:.1f} m/s"
                      + ("" if gap is None else f" gap {gap:.1f} m AEB {STATE_NAMES.get(act_brake.state)}"), flush=True)
                last = time.time()
            if a.scenario == "stopped_lead":                     # end 2 s after standstill, or after a collision
                if act_brake.engaged and v_fwd < 0.05:
                    stopped_since = stopped_since if stopped_since is not None else t
                    if t - stopped_since > 2.0:
                        break
                if collisions and t - (collisions[0][0]) > 2.0:
                    break
            if a.scenario in ("pass_through", "adjacent_slow"):     # end once every object is 10 m behind
                if obj_x_min is not None and obj_x_min < -10.0:
                    break
                if collisions and t - collisions[0][0] > 2.0:
                    break
        wall = time.time() - t0
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)
        snaps_a = np.array(snaps)
        offs = [float(c - snaps_a[np.argmin(np.abs(snaps_a - c))]) for c in cam_stamps
                if snaps_a[0] <= c <= snaps_a[-1] + a.dt]
        sw_steps = np.abs(np.diff(np.degrees(steer_road))) * STEERING_RATIO
        ticks = len(snaps)
        rep.update({
            "ticks": ticks, "sim_s": round(ticks * a.dt, 2), "wall_s": round(wall, 2),
            "real_time_factor": round(ticks * a.dt / wall, 2),
            "speed_mps": {"mean": round(statistics.mean(speeds), 2), "max": round(max(speeds), 2),
                          "last_half_mean": round(statistics.mean(speeds[ticks // 2:]), 2)},
            "yaw_rate_rad_s_abs_max": round(max(abs(x) for x in yaw_rates), 3),
            "road_wheel_angle_deg_abs_max": round(math.degrees(max(abs(x) for x in steer_road)), 2),
            "steering_wheel_step_deg_per_tick_max": round(float(sw_steps.max()), 2) if len(sw_steps) else None,
            "collisions": [{"t_s": round(c[0] - snaps[0], 2), "with": c[1], "impulse": round(c[2], 1),
                            "ego_speed_mps": round(c[3], 2)} for c in collisions[:20]],
            "collision_count": len(collisions),
            "time_base_check": {
                "camera_info_received": len(cam_stamps), "compared": len(offs),
                "offset_to_nearest_tick_s_median": round(statistics.median(offs), 6) if offs else None,
                "offset_abs_max_s": round(max(abs(o) for o in offs), 6) if offs else None}})
        if a.scenario == "stopped_lead":
            rep["stopped_lead"] = summarize_stopped_lead(timeline, collisions, snaps[0], a)
        if a.scenario in ("pass_through", "adjacent_slow"):
            rep["false_activation"] = summarize_false_activation(timeline, collisions, a)
        if a.scenario == "brake_map":
            rows = []
            for c in bm["cycles"]:
                S = np.array(c["samples"])
                def med(lo, hi, S=S):
                    sel = (S[:, 0] >= lo) & (S[:, 0] < hi)
                    return round(float(np.median(S[sel, 1])), 2) if sel.sum() >= 3 else None
                rows.append({"pedal": c["pedal"], "v0_mps": round(c["v0"], 2),
                             "speed_overshoot_mps": round(c["overshoot"], 2),
                             "decel_mps2_at_8_14": med(8, 14), "at_3_8": med(3, 8), "below_3": med(0.05, 3),
                             "peak_decel_mps2": round(float(S[:, 1].max()), 2),
                             "stop_distance_m": round(float(np.sum(S[:, 0]) * a.dt), 1)})
            rep["brake_map"] = rows
            pathlib.Path(a.out).with_name("brake_map_samples.json").write_text(
                json.dumps([{"pedal": c["pedal"], "samples": c["samples"]} for c in bm["cycles"]]))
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
    if timeline:
        out.with_name(out.stem + "_timeline.json").write_text(json.dumps(timeline))
    if a.chase_cam:
        pathlib.Path(a.chase_cam, "index.json").write_text(json.dumps(sorted(chase_frames, key=lambda f: f["t"])))
    g = rep["geometry"]
    pathlib.Path(a.params_out).write_text(
        "# ego_motion calibration for the simulated vehicle, written by tools/carla/sim_driver.py\n"
        f"# vehicle {a.vehicle}; values from CARLA's physics model (ADR-0016 rule 7)\n"
        "/**:\n  ros__parameters:\n"
        f"    wheel_radius_m: {0.5 * (g['wheel_radius_m'][2] + g['wheel_radius_m'][3]):.4f}\n"
        f"    wheelbase_m: {g['wheelbase_m']:.3f}\n"
        f"    steering_ratio: {STEERING_RATIO}\n"
        "    steering_offset_rad: 0.0\n    wheel_delay_s: 0.0\n    imu_sign: 1.0\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "geometry"}, indent=2), flush=True)
    print(f"saved {out} and {a.params_out}")


def summarize_false_activation(tl, collisions, a):
    """FMVSS 127 S5.3 style: no automatic braking with peak additional deceleration of 0.25 g or more."""
    states = [r["state"] for r in tl]
    r30 = next((r for r in tl if r.get("obj_x_min") is not None and r["obj_x_min"] < 30.0), None)
    peak_model = max((r["a_model"] for r in tl), default=0.0)
    res = {"scenario": a.scenario, "target_speed_kph": round(a.speed * 3.6, 1),
           "test_speed_kph_at_30m": None if r30 is None else round(r30["v"] * 3.6, 2),
           "objects_passed": any(r.get("obj_x_min") is not None and r["obj_x_min"] <= -9.99 for r in tl),
           "ended_stopped": tl[-1]["v"] < 0.3,
           "max_aeb_state": STATE_NAMES.get(max(states)), "fcw": max(states) >= 2, "braking": max(states) >= 3,
           "peak_requested_decel_mps2": max(r["a_req"] for r in tl),
           "peak_model_decel_mps2": round(peak_model, 2), "collision": bool(collisions)}
    # FMVSS 127 S9.3.3: the test ends when the vehicle stops or passes the devices; FCW is allowed, braking is not
    res["pass_s5_3_style"] = ((not res["collision"]) and peak_model < 0.25 * G
                              and (res["objects_passed"] or res["ended_stopped"]))
    f = next((r for r in tl if r["state"] >= 2), None)
    if f is not None:
        k = f["yaw_rate"] / max(f["v"], 1.0)
        res["at_first_fcw"] = {"t_s": round(f["t"] - tl[0]["t"], 2), "objs_xy": f.get("objs_xy"),
                               "yaw_rate_rad_s": f["yaw_rate"], "path_curvature_1pm": round(k, 5),
                               "path_lateral_at_objs_m": [round(o[1] - 0.5 * k * o[0] ** 2, 2)
                                                          for o in (f.get("objs_xy") or [])]}
        res["first_fcw"] = {"obj_x_min_m": f.get("obj_x_min"), "speed_kph": round(f["v"] * 3.6, 1),
                            "ttc_s": None if f["ttc"] == float("inf") else round(f["ttc"], 2)}
    return res


def summarize_stopped_lead(tl, collisions, t_start, a):
    def first(cond):
        return next((r for r in tl if cond(r)), None)

    res = {"target_speed_mps": a.speed, "lead_distance_m": a.lead_distance,
           "brake_model": {"type": a.brake_model, "tau_s": a.brake_tau, "max_mps2": a.brake_max}}
    for name, code in (("fcw", 2), ("partial_brake", 3), ("full_brake", 4)):
        r = first(lambda r, c=code: r["state"] >= c)
        res[name] = None if r is None else {"t_s": round(r["t"] - t_start, 2), "gap_m": r["gap"],
                                            "speed_mps": r["v"], "ttc_s": round(r["ttc"], 2)}
    brk = first(lambda r: r["a_req"] > 0)
    res["speed_at_first_brake_request_mps"] = None if brk is None else brk["v"]
    gaps = [r["gap"] for r in tl if r["gap"] is not None]
    res["final_gap_m"] = gaps[-1] if gaps else None
    res["min_gap_m"] = min(gaps) if gaps else None
    res["collision"] = bool(collisions)
    res["impact_speed_mps"] = round(collisions[0][3], 2) if collisions else None
    after = [r for r in tl if brk is not None and r["t"] >= brk["t"]]
    res["peak_decel_achieved_mps2"] = max((r["a_meas"] for r in after), default=None)
    res["aeb_released_before_standstill"] = any(r["a_req"] == 0 and r["v"] > 0.3 for r in after)
    track = [r for r in after if r.get("v_model") is not None]
    if a.brake_model == "lag" and track:
        err = [abs(r["v"] - r["v_model"]) for r in track]
        res["actual_vs_model_speed_abs_err_mps_median_max"] = [round(statistics.median(err), 3),
                                                               round(max(err), 3)]
    fcw = first(lambda r: r["state"] >= 2)
    if fcw is not None:
        dev_kph = (fcw["v"] - a.speed) * 3.6
        res["test_speed_at_fcw_kph"] = round(fcw["v"] * 3.6, 2)
        res["test_speed_within_fmvss127_tolerance_1p6kph"] = abs(dev_kph) <= 1.6
    delays = [r["cmd_delay"] for r in tl if r["cmd_delay"] is not None]
    res["object_to_command_applied_delay_s_median_max"] = (
        [round(statistics.median(delays), 3), round(max(delays), 3)] if delays else None)
    return res


if __name__ == "__main__":
    main()
