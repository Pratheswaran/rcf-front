"""Build ROS 2 messages from front-sensor data and write them to MCAP (via the rosbags library).

Topics written for one scene:
  /tf                              tf2_msgs/TFMessage           world->base_link, base_link->sensors
  /camera/front/image/compressed   sensor_msgs/CompressedImage  original JPEG bytes (no re-encoding)
  /camera/front/camera_info        sensor_msgs/CameraInfo
  /radar/front/points              sensor_msgs/PointCloud2      x, y, z, rcs, vx_comp, vy_comp, dyn_prop
  /perception/gt_boxes             visualization_msgs/MarkerArray  labelled boxes at keyframes (2 Hz)
  /vehicle/twist                   geometry_msgs/TwistStamped   CAN 'pose' channel (ego velocity, yaw rate)
  /vehicle/wheel_speeds            sensor_msgs/JointState       CAN 'zoe_veh_info' wheel speeds [rpm]
  /vehicle/imu                     sensor_msgs/Imu              CAN 'ms_imu' rotation rate, acceleration
  /vehicle/steering                sensor_msgs/JointState       CAN 'steeranglefeedback' [rad, + = left]
"""
from __future__ import annotations

import numpy as np
from rosbags.typesys import Stores, get_typestore

TYPESTORE = get_typestore(Stores.ROS2_HUMBLE)
T = TYPESTORE.types

CLASS_COLORS = {  # r, g, b
    "car": (0.20, 0.55, 0.95),
    "truck_bus": (0.95, 0.60, 0.10),
    "pedestrian": (0.90, 0.20, 0.20),
    "cyclist": (0.60, 0.30, 0.90),
}
RADAR_CLOUD_FIELDS = ("x", "y", "z", "rcs", "vx", "vy", "vx_comp", "vy_comp", "dyn_prop")


def stamp(us: int):
    """nuScenes microsecond timestamp -> builtin_interfaces/Time."""
    return T["builtin_interfaces/msg/Time"](sec=int(us // 1_000_000), nanosec=int(us % 1_000_000) * 1000)


def header(us: int, frame_id: str):
    return T["std_msgs/msg/Header"](stamp=stamp(us), frame_id=frame_id)


def transform_stamped(us: int, parent: str, child: str, translation, quat_wxyz):
    w, x, y, z = quat_wxyz
    return T["geometry_msgs/msg/TransformStamped"](
        header=header(us, parent),
        child_frame_id=child,
        transform=T["geometry_msgs/msg/Transform"](
            translation=T["geometry_msgs/msg/Vector3"](x=float(translation[0]), y=float(translation[1]),
                                                        z=float(translation[2])),
            rotation=T["geometry_msgs/msg/Quaternion"](x=float(x), y=float(y), z=float(z), w=float(w)),
        ),
    )


def tf_message(transforms):
    return T["tf2_msgs/msg/TFMessage"](transforms=list(transforms))


def compressed_image(us: int, frame_id: str, jpeg_bytes: bytes):
    return T["sensor_msgs/msg/CompressedImage"](
        header=header(us, frame_id), format="jpeg", data=np.frombuffer(jpeg_bytes, dtype=np.uint8))


def camera_info(us: int, frame_id: str, K: np.ndarray, width: int, height: int):
    P = np.zeros((3, 4))
    P[:3, :3] = K
    return T["sensor_msgs/msg/CameraInfo"](
        header=header(us, frame_id), height=height, width=width, distortion_model="plumb_bob",
        d=np.zeros(5), k=np.asarray(K, dtype=np.float64).reshape(9), r=np.eye(3).reshape(9),
        p=P.reshape(12), binning_x=0, binning_y=0,
        roi=T["sensor_msgs/msg/RegionOfInterest"](x_offset=0, y_offset=0, height=0, width=0, do_rectify=False),
    )


def pointcloud2(us: int, frame_id: str, columns: dict):
    """PointCloud2 with float32 fields, one per entry of `columns` (name -> (N,) array)."""
    names = list(columns)
    n = len(next(iter(columns.values())))
    data = np.stack([np.asarray(columns[k], dtype=np.float32) for k in names], axis=1)
    fields = [T["sensor_msgs/msg/PointField"](name=k, offset=4 * i, datatype=7, count=1)  # 7 = FLOAT32
              for i, k in enumerate(names)]
    return T["sensor_msgs/msg/PointCloud2"](
        header=header(us, frame_id), height=1, width=n, fields=fields, is_bigendian=False,
        point_step=4 * len(names), row_step=4 * len(names) * n,
        data=np.frombuffer(data.tobytes(), dtype=np.uint8), is_dense=True)


def box_marker_array(us: int, frame_id: str, boxes, groups, lifetime_s: float = 0.6):
    """MarkerArray of semi-transparent cubes, one per labelled box (boxes: nuScenes Box objects)."""
    markers = [T["visualization_msgs/msg/Marker"](
        header=header(us, frame_id), ns="gt", id=0, type=1, action=3,  # action 3 = DELETEALL
        pose=_pose([0, 0, 0], [1, 0, 0, 0]), scale=_vec3([1, 1, 1]), color=_rgba((0, 0, 0), 0.0),
        lifetime=_duration(0), frame_locked=False, points=[], colors=[], texture_resource="",
        texture=T["sensor_msgs/msg/CompressedImage"](header=header(us, ""), format="", data=np.zeros(0, np.uint8)),
        uv_coordinates=[], text="", mesh_resource="",
        mesh_file=T["visualization_msgs/msg/MeshFile"](filename="", data=np.zeros(0, np.uint8)),
        mesh_use_embedded_materials=False)]
    for i, (box, group) in enumerate(zip(boxes, groups), start=1):
        w, l, h = box.wlh
        markers.append(T["visualization_msgs/msg/Marker"](
            header=header(us, frame_id), ns="gt", id=i, type=1, action=0,  # type 1 = CUBE, action 0 = ADD
            pose=_pose(box.center, box.orientation.elements), scale=_vec3([l, w, h]),
            color=_rgba(CLASS_COLORS[group], 0.45), lifetime=_duration(lifetime_s), frame_locked=False,
            points=[], colors=[], texture_resource="",
            texture=T["sensor_msgs/msg/CompressedImage"](header=header(us, ""), format="", data=np.zeros(0, np.uint8)),
            uv_coordinates=[], text=group, mesh_resource="",
            mesh_file=T["visualization_msgs/msg/MeshFile"](filename="", data=np.zeros(0, np.uint8)),
            mesh_use_embedded_materials=False))
    return T["visualization_msgs/msg/MarkerArray"](markers=markers)


def twist_stamped(us: int, frame_id: str, vel_xyz, rate_xyz):
    return T["geometry_msgs/msg/TwistStamped"](
        header=header(us, frame_id),
        twist=T["geometry_msgs/msg/Twist"](linear=_vec3(vel_xyz), angular=_vec3(rate_xyz)))


def wheel_speeds(us: int, fl: float, fr: float, rl: float, rr: float):
    return T["sensor_msgs/msg/JointState"](
        header=header(us, "base_link"), name=["fl", "fr", "rl", "rr"],
        position=np.zeros(0), velocity=np.array([fl, fr, rl, rr], dtype=np.float64), effort=np.zeros(0))


def imu(us: int, rotation_rate, linear_accel):
    no_orientation = np.zeros(9)
    no_orientation[0] = -1.0   # REP 145: orientation not provided
    return T["sensor_msgs/msg/Imu"](
        header=header(us, "base_link"),
        orientation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0),
        orientation_covariance=no_orientation,
        angular_velocity=_vec3(rotation_rate), angular_velocity_covariance=np.zeros(9),
        linear_acceleration=_vec3(linear_accel), linear_acceleration_covariance=np.zeros(9))


def steering(us: int, steering_wheel_rad: float):
    return T["sensor_msgs/msg/JointState"](
        header=header(us, "base_link"), name=["steering_wheel"],
        position=np.array([steering_wheel_rad], dtype=np.float64), velocity=np.zeros(0), effort=np.zeros(0))


def serialize(msg) -> bytes:
    return TYPESTORE.serialize_cdr(msg, msg.__msgtype__)


def _vec3(v):
    return T["geometry_msgs/msg/Vector3"](x=float(v[0]), y=float(v[1]), z=float(v[2]))


def _pose(position, quat_wxyz):
    w, x, y, z = quat_wxyz
    return T["geometry_msgs/msg/Pose"](
        position=T["geometry_msgs/msg/Point"](x=float(position[0]), y=float(position[1]), z=float(position[2])),
        orientation=T["geometry_msgs/msg/Quaternion"](x=float(x), y=float(y), z=float(z), w=float(w)))


def _rgba(rgb, a):
    return T["std_msgs/msg/ColorRGBA"](r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=float(a))


def _duration(seconds: float):
    return T["builtin_interfaces/msg/Duration"](sec=int(seconds), nanosec=int((seconds % 1) * 1e9))
