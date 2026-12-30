import math

import numpy as np

from rcf.sim.carla_adapter import (DYN_MOVING, DYN_ONCOMING, DYN_STATIONARY, RadarConfig, bgra_to_rgb,
                                   camera_matrix, convert_radar)

CFG = RadarConfig()


def carla_scan(points_xyz, true_radial):
    """Build CARLA-style radar rows: velocity reported tick/sensor_tick too large (ADR-0018)."""
    p = np.asarray(points_xyz, float)
    return np.column_stack([p, np.asarray(true_radial, float) / CFG.velocity_scale])


def static_radial(p, vx, vy, wz, cfg=CFG):
    vs = np.array([vx - wz * cfg.mount_xyz[1], vy + wz * cfg.mount_xyz[0], 0.0])
    yaw = math.radians(cfg.mount_yaw_deg)
    vsr = np.array([math.cos(yaw) * vs[0] + math.sin(yaw) * vs[1], -math.sin(yaw) * vs[0] + math.cos(yaw) * vs[1], 0])
    u = p / np.linalg.norm(p, axis=1, keepdims=True)
    return -(u @ vsr)


def test_camera_matrix_matches_nuscenes_focal_length():
    K = camera_matrix(1600, 900, 64.56)
    assert abs(K[0, 0] - 1266.4) < 0.5 and K[0, 0] == K[1, 1]
    assert K[0, 2] == 800 and K[1, 2] == 450


def test_bgra_to_rgb_channel_order_and_row_padding():
    w, h, step = 2, 1, 12   # 4 bytes padding per row
    buf = bytes([10, 20, 30, 255, 1, 2, 3, 255, 0, 0, 0, 0])
    rgb = bgra_to_rgb(buf, w, h, step)
    assert rgb.shape == (1, 2, 3) and rgb[0, 0].tolist() == [30, 20, 10] and rgb[0, 1].tolist() == [3, 2, 1]


def test_static_targets_straight_driving_are_stationary_with_zero_velocity():
    p = np.array([[20.0, 0.0, 0.3], [15.0, 6.0, 0.4], [30.0, -9.0, 0.6]])
    cols, st = convert_radar(carla_scan(p, static_radial(p, 15.0, 0.0, 0.0)), 15.0, 0.0, 0.0)
    assert st["out"] == 3
    assert np.allclose(cols["vx_comp"], 0, atol=1e-9) and np.allclose(cols["vy_comp"], 0, atol=1e-9)
    assert (cols["dyn_prop"] == DYN_STATIONARY).all()
    assert np.allclose(np.hypot(cols["vx"], cols["vy"]), np.abs(static_radial(p, 15, 0, 0)) *
                       np.linalg.norm(p[:, :2], axis=1) / np.linalg.norm(p, axis=1))
    assert np.allclose(cols["rcs"], 6.5)


def test_static_target_in_a_turn_needs_the_lever_arm():
    p = np.array([[10.0, 8.0, 0.2]])
    vx, wz = 10.0, 0.3
    cols, _ = convert_radar(carla_scan(p, static_radial(p, vx, 0.0, wz)), vx, 0.0, wz)
    assert abs(cols["vx_comp"][0]) < 1e-9 and cols["dyn_prop"][0] == DYN_STATIONARY
    # ignoring the lever arm would leave a residual of yaw rate x mount distance, seen along the beam
    no_arm = static_radial(p, vx, 0.0, 0.0)[0] - static_radial(p, vx, 0.0, wz)[0]
    u = p[0] / np.linalg.norm(p[0])
    yaw = math.radians(CFG.mount_yaw_deg)
    expected = wz * CFG.mount_xyz[0] * (math.cos(yaw) * u[1] + math.sin(yaw) * u[0])
    assert abs(no_arm - expected) < 1e-9 and abs(no_arm) > 0.5


def test_oncoming_and_receding_vehicles():
    p = np.array([[40.0, 0.0, 0.5], [25.0, 0.0, 0.5]])
    ego = 10.0
    v_target = np.array([[-5.0, 0.0, 0.0], [15.0, 0.0, 0.0]])  # oncoming 5 m/s; leading car 15 m/s (radar frame)
    u = p / np.linalg.norm(p, axis=1, keepdims=True)
    radial_over_ground = np.sum(u * v_target, axis=1)
    true = radial_over_ground + static_radial(p, ego, 0.0, 0.0)   # relative = target - sensor, along the beam
    cols, _ = convert_radar(carla_scan(p, true), ego, 0.0, 0.0)
    assert cols["dyn_prop"].tolist() == [DYN_ONCOMING, DYN_MOVING]
    assert np.allclose(cols["vx_comp"], radial_over_ground * u[:, 0], atol=1e-9)
    assert np.allclose(cols["vy_comp"], radial_over_ground * u[:, 1], atol=1e-9)


def test_road_returns_and_absurd_values_are_dropped():
    p = np.array([[8.0, 0.0, -0.45], [8.0, 0.0, -0.25], [20.0, 0.0, 0.0]])  # heights 0.05, 0.25, 0.50 m
    scan = carla_scan(p, static_radial(p, 10.0, 0.0, 0.0))
    scan = np.vstack([scan, [30.0, 0.0, 0.5, -7000.0]])
    cols, st = convert_radar(scan, 10.0, 0.0, 0.0)
    assert st == {"in": 4, "absurd": 1, "ground": 1, "out": 2}
    assert np.allclose(cols["x"], [8.0, 20.0])


def test_empty_scan():
    cols, st = convert_radar(np.zeros((0, 4)), 5.0, 0.0, 0.0)
    assert st["out"] == 0 and all(len(v) == 0 for v in cols.values())
