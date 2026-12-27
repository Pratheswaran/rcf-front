"""Round-trip tests for the ROS 2 message builders: build -> write MCAP -> read -> check values."""
import numpy as np
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion
from rosbags.rosbag2 import Reader, StoragePlugin, Writer

from rcf.data import mcap_export as m

US = 1532402927647951  # a real nuScenes timestamp in microseconds


def _roundtrip(tmp_path, topic, msg):
    bag = tmp_path / "bag"
    with Writer(bag, version=8, storage_plugin=StoragePlugin.MCAP) as w:
        conn = w.add_connection(topic, msg.__msgtype__, typestore=m.TYPESTORE)
        w.write(conn, US * 1000, m.serialize(msg))
    with Reader(bag) as r:
        (conn, t, raw), = list(r.messages())
        return t, m.TYPESTORE.deserialize_cdr(raw, conn.msgtype)


def test_timestamp_conversion_keeps_microseconds():
    s = m.stamp(US)
    assert s.sec == 1532402927 and s.nanosec == 647951000


def test_radar_pointcloud_roundtrip(tmp_path):
    cols = {k: np.arange(4, dtype=np.float32) + i for i, k in enumerate(m.RADAR_CLOUD_FIELDS)}
    t, pc = _roundtrip(tmp_path, "/radar/front/points", m.pointcloud2(US, "radar_front", cols))
    assert t == US * 1000 and pc.width == 4
    arr = np.frombuffer(pc.data.tobytes(), dtype=np.float32).reshape(pc.width, len(m.RADAR_CLOUD_FIELDS))
    np.testing.assert_allclose(arr[:, 0], [0, 1, 2, 3])          # x
    last = len(m.RADAR_CLOUD_FIELDS) - 1
    np.testing.assert_allclose(arr[:, -1], np.arange(4) + last)  # dyn_prop (last field)
    assert [f.name for f in pc.fields] == list(m.RADAR_CLOUD_FIELDS)


def test_jpeg_bytes_are_stored_unchanged(tmp_path):
    jpeg = b"\xff\xd8 fake jpeg \xff\xd9"
    _, img = _roundtrip(tmp_path, "/camera/front/image/compressed", m.compressed_image(US, "cam_front", jpeg))
    assert img.data.tobytes() == jpeg and img.format == "jpeg"


def test_box_markers_keep_pose_and_size(tmp_path):
    box = Box([10.0, -2.0, 1.0], [1.8, 4.5, 1.6], Quaternion(axis=[0, 0, 1], angle=0.5))  # wlh
    _, arr = _roundtrip(tmp_path, "/perception/gt_boxes", m.box_marker_array(US, "world", [box], ["car"]))
    clear, cube = arr.markers
    assert clear.action == 3 and cube.action == 0 and cube.text == "car"
    assert (cube.scale.x, cube.scale.y) == (4.5, 1.8)              # length along x, width along y
    assert abs(cube.pose.orientation.w - box.orientation.w) < 1e-9


def test_imu_and_steering_roundtrip(tmp_path):
    t, msg = _roundtrip(tmp_path / "imu", "/vehicle/imu", m.imu(US, [0.01, 0.02, 0.15], [0.3, 0.0, 9.81]))
    assert t == US * 1000 and abs(msg.angular_velocity.z - 0.15) < 1e-12 and msg.orientation_covariance[0] == -1
    t, msg = _roundtrip(tmp_path / "steer", "/vehicle/steering", m.steering(US, -0.25))
    assert list(msg.name) == ["steering_wheel"] and msg.position[0] == -0.25
