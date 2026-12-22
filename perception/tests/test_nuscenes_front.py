"""Tests for the nuScenes front-sensor adapter."""
import os

import numpy as np
import pytest

from rcf.data.nuscenes_front import (
    IMAGE_HEIGHT, IMAGE_WIDTH, RADAR_FIELDS, FrontSample, apply_transform,
    iter_scene_samples, load_front_sample, project_radar_to_image,
)

DATAROOT = os.environ.get("NUSCENES_ROOT", "/datasets/nuscenes")
needs_data = pytest.mark.skipif(
    not os.path.isdir(os.path.join(DATAROOT, "v1.0-mini")), reason="nuScenes-mini not available"
)


def test_apply_transform_translation_and_rotation():
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # 90 deg yaw
    T[:3, 3] = [1.0, 2.0, 3.0]
    out = apply_transform(T, np.array([[1.0, 0.0, 0.0]]))
    np.testing.assert_allclose(out, [[1.0, 3.0, 3.0]])


def test_projection_of_point_straight_ahead_lands_on_principal_point():
    K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    cam_to_ego = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
    pts = np.zeros((1, len(RADAR_FIELDS)))
    pts[0, :3] = [20.0, 0.0, 0.0]  # 20 m straight ahead in the radar/ego frame
    sample = FrontSample("t", "s", 0, 0, None, K, cam_to_ego, np.eye(4), np.eye(4), np.eye(4), pts)
    uv, depth, keep = project_radar_to_image(sample)
    assert keep.all()
    np.testing.assert_allclose(uv, [[800.0, 450.0]], atol=1e-9)
    np.testing.assert_allclose(depth, [20.0])


@pytest.fixture(scope="module")
def nusc():
    from nuscenes.nuscenes import NuScenes
    return NuScenes("v1.0-mini", DATAROOT, verbose=False)


@needs_data
def test_first_sample_loads(nusc):
    s = load_front_sample(nusc, nusc.sample[0]["token"])
    assert s.image_path.exists()
    assert s.radar_points.shape[1] == len(RADAR_FIELDS)
    assert s.cam_intrinsic.shape == (3, 3)
    assert len(s.boxes_ego) > 0


@needs_data
def test_radar_lag_is_small_for_every_sample_of_a_scene(nusc):
    lags = [load_front_sample(nusc, t).radar_lag_s for t in iter_scene_samples(nusc, "scene-0061")]
    assert max(abs(lag) for lag in lags) < 0.1


@needs_data
def test_projected_points_are_inside_the_image(nusc):
    s = load_front_sample(nusc, nusc.sample[0]["token"])
    uv, depth, keep = project_radar_to_image(s)
    assert keep.sum() > 0
    assert (uv[:, 0] >= 0).all() and (uv[:, 0] < IMAGE_WIDTH).all()
    assert (uv[:, 1] >= 0).all() and (uv[:, 1] < IMAGE_HEIGHT).all()
    assert (depth > 1.0).all()
