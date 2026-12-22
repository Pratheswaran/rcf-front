"""Tests for perception-zone and class helpers."""
import numpy as np
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion

from rcf.data.front_zone import class_group, in_zone, points_in_box_bev


def test_class_groups():
    assert class_group("vehicle.car") == "car"
    assert class_group("vehicle.bus.rigid") == "truck_bus"
    assert class_group("human.pedestrian.adult") == "pedestrian"
    assert class_group("vehicle.bicycle") == "cyclist"
    assert class_group("movable_object.barrier") is None


def test_zone_limits():
    x = np.array([10.0, 10.0, 60.0, -5.0, 10.0])
    y = np.array([0.0, 5.0, 0.0, 0.0, 10.0])  # last one is at 45 deg
    np.testing.assert_array_equal(in_zone(x, y), [True, True, False, False, False])


def test_point_in_rotated_box_footprint():
    box = Box(center=[20.0, 0.0, 0.5], size=[2.0, 4.0, 1.5],  # w, l, h
              orientation=Quaternion(axis=[0, 0, 1], angle=np.pi / 2))  # length along ego y
    pts = np.array([[20.0, 1.9], [21.9, 0.0], [20.0, 2.6]])
    np.testing.assert_array_equal(points_in_box_bev(box, pts, margin_m=0.5), [True, False, False])
