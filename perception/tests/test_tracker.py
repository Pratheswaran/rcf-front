import numpy as np

from rcf.track import Det, Tracker, time_to_collision
from rcf.track.ukf import ctrv_f


def noisy_det(rng, x, y, vx, vy, cls=0, pos_sd=0.5, vel_sd=1.0):
    return Det(x + rng.normal(0, pos_sd), y + rng.normal(0, pos_sd), vx + rng.normal(0, vel_sd),
               vy + rng.normal(0, vel_sd), cls, 0.8, pos_sd ** 2, vel_sd ** 2)


def test_ctrv_motion_follows_a_circle():
    s = np.array([0.0, 0.0, 10.0, 0.0, 0.2])
    for _ in range(30):
        s = ctrv_f(s, 0.1)
    assert np.allclose(s[:2], [50 * np.sin(0.6), 50 * (1 - np.cos(0.6))], atol=1e-6)


def test_turning_car_one_confirmed_track_and_better_velocity():
    rng = np.random.default_rng(0)
    trk = Tracker()
    s = np.array([10.0, 0.0, 10.0, 0.0, 0.15])          # true CTRV state
    errs_meas, errs_trk, yaw_rates = [], [], []
    for k in range(20):                                  # 2 Hz, 10 s
        t = 0.5 * k
        v_true = s[2] * np.array([np.cos(s[3]), np.sin(s[3])])
        d = noisy_det(rng, s[0], s[1], *v_true)
        tracks = trk.step(t, [d])
        if k >= 6:
            errs_meas.append(np.hypot(d.vx - v_true[0], d.vy - v_true[1]))
            errs_trk.append(np.linalg.norm(tracks[0].velocity - v_true))
            yaw_rates.append(tracks[0].yaw_rate)
        s = ctrv_f(s, 0.5)
    assert len(trk.tracks) == 1 and trk.tracks[0].confirmed and trk.tracks[0].id == trk.tracks[0].id
    assert np.mean(errs_trk) < 0.8 * np.mean(errs_meas)     # ~0.68 with the default (generous) process noise
    # yaw rate is weakly observable from noisy 2 Hz velocities (per-step spread ~0.14 rad/s), but unbiased
    assert abs(np.mean(yaw_rates) - 0.15) < 0.06


def test_two_pedestrians_keep_their_ids():
    rng = np.random.default_rng(1)
    trk = Tracker()
    ids = None
    for k in range(12):
        t = 0.5 * k
        dets = [noisy_det(rng, 15 + 1.2 * t, 3.0, 1.2, 0.0, cls=2, pos_sd=0.2, vel_sd=0.3),
                noisy_det(rng, 15 - 1.2 * t + 10, -3.0, -1.2, 0.0, cls=2, pos_sd=0.2, vel_sd=0.3)]
        tracks = trk.step(t, dets)
        if k == 2:
            ids = sorted(tr.id for tr in tracks)
    assert sorted(tr.id for tr in trk.tracks) == ids
    assert all(tr.confirmed and tr.model == "cv" for tr in trk.tracks)


def test_clutter_is_not_confirmed_and_lost_tracks_are_deleted():
    trk = Tracker()
    trk.step(0.0, [Det(20, 5, 0, 0, 0, 0.4, 0.25, 1.0)])     # one-off false positive
    for k in range(1, 4):
        trk.step(0.5 * k, [])
    assert trk.tracks == []
    for k in range(3):                                       # a real object, then it disappears
        trk.step(2.0 + 0.5 * k, [Det(30, 0, 0, 0, 0, 0.9, 0.25, 1.0)])
    assert trk.tracks[0].confirmed
    e_before = trk.tracks[0].existence
    for k in range(3):
        trk.step(3.5 + 0.5 * k, [])
    assert trk.tracks and trk.tracks[0].existence < e_before   # coasting, less sure
    trk.step(5.0, [])
    assert trk.tracks == []                                   # deleted after 4 misses


def test_time_to_collision():
    assert time_to_collision((23.4, 0.0), (-10.0, 0.0), 4.0, 1.8) == (23.4 - 2.0 - 3.4) / 10.0
    assert time_to_collision((23.4, 0.0), (2.0, 0.0), 4.0, 1.8) == float("inf")     # moving away
    assert time_to_collision((23.4, 5.0), (-10.0, 0.0), 4.0, 1.8) == float("inf")   # outside the corridor
