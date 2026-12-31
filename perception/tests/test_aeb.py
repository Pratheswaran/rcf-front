import math

from rcf.aeb import (FCW, FULL_BRAKE, OFF, PARTIAL_BRAKE, STANDBY, Aeb, AebParams, Target, path_confirmed, path_ttc,
                     simulate_approach)


def states(log):
    seq = []
    for _, s, _, _ in log:
        if not seq or seq[-1] != s:
            seq.append(s)
    return seq


def test_stationary_target_staged_braking_avoids_collision():
    log, min_gap = simulate_approach(v0=13.9, gap0=50.0,          # 50 km/h towards a stopped car
                                     params=AebParams(use_required_decel=False))   # TTC-only staging
    seq = states(log)
    assert seq[:4] == [STANDBY, FCW, PARTIAL_BRAKE, FULL_BRAKE]
    assert min_gap > 0.0 and log[-1][3] <= 0.3
    t_fcw = next(t for t, s, _, _ in log if s == FCW)
    t_brake = next(t for t, s, _, _ in log if s == PARTIAL_BRAKE)
    assert t_brake - t_fcw >= 0.8                                   # warning comes well before braking


def test_degraded_mode_warns_but_never_brakes():
    log, min_gap = simulate_approach(v0=13.9, gap0=50.0, degraded=True)
    assert max(s for _, s, _, _ in log) == FCW
    assert min_gap <= 0.0                                           # demo: without braking it collides


def test_parked_car_on_curve_outside_path():
    # ego on a left curve of radius 50 m (10 m/s, 0.2 rad/s); car parked straight ahead, 25 m
    tg = Target(1, 25.0, 0.0, 0.0, 0.0, 4.5, 1.9, 0.99)
    assert math.isinf(path_ttc(tg, 10.0, 0.2, AebParams())[0])                       # curved: outside the arc
    assert path_ttc(tg, 10.0, 0.2, AebParams(curved_path=False))[0] < 2.6             # straight: false target
    on_arc = Target(2, 25.0, 0.5 * 0.02 * 25.0 ** 2, 0.0, 0.0, 4.5, 1.9, 0.99)        # same car on the arc
    assert path_ttc(on_arc, 10.0, 0.2, AebParams())[0] < math.inf


def test_one_frame_ghost_is_filtered():
    aeb = Aeb()
    ghost = Target(5, 10.0, 0.0, 0.0, 0.0, 4.5, 1.9, 0.99)          # TTC ~0.3 s at 14 m/s
    assert aeb.step(0.0, 14.0, 0.0, []).state == STANDBY
    assert aeb.step(0.08, 14.0, 0.0, [ghost]).state == STANDBY      # requested, not yet confirmed
    assert aeb.step(0.16, 14.0, 0.0, []).state == STANDBY           # gone: request cancelled
    assert aeb.step(0.24, 14.0, 0.0, []).state == STANDBY


def test_low_speed_off_and_low_existence_ignored():
    aeb = Aeb()
    close = Target(1, 6.0, 0.0, 0.0, 0.0, 4.5, 1.9, 0.99)
    assert aeb.step(0.0, 2.0, 0.0, [close]).state == OFF
    weak = Target(2, 10.0, 0.0, 0.0, 0.0, 4.5, 1.9, 0.3)
    for k in range(5):
        cmd = aeb.step(0.1 * (k + 1), 14.0, 0.0, [weak])
    assert cmd.state == STANDBY and cmd.target_id == 0


def test_release_after_threat_clears():
    aeb = Aeb()
    lead = Target(1, 30.0, 0.0, 3.0, 0.0, 4.5, 1.9, 0.99)            # 14 m/s vs 3 m/s: TTC ~2.2 s
    for k in range(4):
        cmd = aeb.step(0.08 * k, 14.0, 0.0, [lead])
    assert cmd.state == FCW
    gone = Target(1, 30.0, 0.0, 14.0, 0.0, 4.5, 1.9, 0.99)           # lead speeds up: no closing
    seq = [aeb.step(0.32 + 0.08 * k, 14.0, 0.0, [gone]).state for k in range(6)]
    assert seq[0] == FCW and seq[-1] == STANDBY                      # held for release_s, then released


def test_lateral_prediction_variant_crossing_pedestrian():
    # pedestrian 10 m ahead, 0.5 m left, walking left at 1.5 m/s; ego 3.6 m/s: reaches the front in ~1.2 s,
    # by then ~2.3 m left: outside the corridor with prediction, inside without it
    ped = Target(1, 10.0, 0.5, 0.0, 1.5, 0.7, 0.7, 0.9)
    assert path_ttc(ped, 3.6, 0.0, AebParams())[0] < 2.6
    assert math.isinf(path_ttc(ped, 3.6, 0.0, AebParams(lateral_prediction=True))[0])
    # pedestrian 2.5 m right walking into the path: ignored now, included with prediction
    cutting_in = Target(2, 10.0, -2.5, 0.0, 1.5, 0.7, 0.7, 0.9)
    assert math.isinf(path_ttc(cutting_in, 3.6, 0.0, AebParams())[0])
    assert path_ttc(cutting_in, 3.6, 0.0, AebParams(lateral_prediction=True))[0] < 2.6


def test_oncoming_ignored_by_default():
    # oncoming car 20 m ahead in path at 8 m/s towards us, ego 7 m/s: TTC ~0.9 s, ignored by the variant
    oncoming = Target(1, 20.0, 0.0, -8.0, 0.0, 4.5, 1.9, 0.9)
    assert path_ttc(oncoming, 7.0, 0.0, AebParams(ignore_oncoming=False))[0] < 1.0
    assert math.isinf(path_ttc(oncoming, 7.0, 0.0, AebParams())[0])          # default: ignored
    # a stopped or slowly reversing car is still a target
    stopped = Target(2, 20.0, 0.0, -1.0, 0.0, 4.5, 1.9, 0.9)
    assert path_ttc(stopped, 7.0, 0.0, AebParams(ignore_oncoming=True))[0] < 2.6


def test_required_decel_staging_is_on_by_default():
    assert AebParams().use_required_decel is True


def test_default_staging_avoids_stopped_car_at_50_and_80kph():
    for v0, gap0 in ((13.9, 50.0), (22.2, 150.0)):
        log, min_gap = simulate_approach(v0=v0, gap0=gap0)
        assert min_gap >= 1.5 and log[-1][3] <= 0.3


def test_required_decel_effective_formula():
    tg = Target(1, 3.4 + 2.25 + 30.0, 0.0, 0.0, 0.0, 4.5, 1.9, 0.99)    # stopped car, gap 30 m
    ttc, req, eff = path_ttc(tg, 20.0, 0.0, AebParams())
    assert abs(ttc - 1.5) < 1e-9 and abs(req - 400.0 / 60.0) < 1e-9
    assert abs(eff - 400.0 / (2.0 * (30.0 - 1.5 - 20.0 * 0.5))) < 1e-9   # after 0.5 s latency and 1.5 m margin


def test_required_decel_staging_avoids_stopped_car_at_80kph():
    _, gap_ttc = simulate_approach(v0=22.2, gap0=150.0, params=AebParams(use_required_decel=False))
    _, gap_req = simulate_approach(v0=22.2, gap0=150.0, params=AebParams(use_required_decel=True))
    assert gap_ttc <= 0.0          # fixed-TTC staging collides even with instant 9 m/s^2 braking (toy model)
    assert gap_req >= 1.5


def _curve_parked_car():
    """CARLA pass-through finding: 80 km/h on a right-hand curve, parked car 1.8 m from the predicted path at 50 m."""
    w, v, x = -0.161, 22.2, 50.0
    return w, v, Target(7, x, -1.8 + 0.5 * (w / v) * x * x, 0.0, 0.0, 4.5, 1.9, 0.99)


def test_path_uncertainty_gate_on_by_default():
    assert AebParams().use_path_uncertainty is True and AebParams().decel_prebrake < 0.25 * 9.81


def test_offset_object_at_long_range_is_in_path_but_not_confirmed():
    w, v, tg = _curve_parked_car()
    assert path_ttc(tg, v, w, AebParams())[2] >= AebParams().req_full     # ADR-0021 would brake at full authority
    assert not path_confirmed(tg, v, w, AebParams())
    centred = Target(8, 40.0, 0.5 * (w / v) * 40.0 ** 2, 0.0, 0.0, 4.5, 1.9, 0.99)
    assert path_confirmed(centred, v, w, AebParams())                       # centred at 40 m: confirmed


def test_unconfirmed_object_gets_prebrake_below_0_25g_not_full_braking():
    w, v, tg = _curve_parked_car()
    for params, want_state, max_decel in ((AebParams(), FCW, 2.0),
                                          (AebParams(use_path_uncertainty=False), FULL_BRAKE, 9.0)):
        aeb = Aeb(params)
        cmds = [aeb.step(0.05 * i, v, w, [tg]) for i in range(20)]
        assert max(c.state for c in cmds) == want_state
        assert max(c.requested_decel for c in cmds) == max_decel


def test_gate_off_reproduces_adr_0021():
    for v0, gap0 in ((13.9, 50.0), (22.2, 150.0)):
        a = simulate_approach(v0=v0, gap0=gap0, params=AebParams(use_path_uncertainty=False))
        b = simulate_approach(v0=v0, gap0=gap0, params=AebParams(use_path_uncertainty=False, path_curv_unc=1.0))
        assert a == b
