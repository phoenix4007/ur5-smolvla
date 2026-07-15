#!/usr/bin/env python3
"""
Evaluate SmolVLA LIBERO trajectories on a UR5 in Gazebo.

This runner keeps policy inference in LIBERO, then replays the exact 7D relative
SmolVLA action sequence on the Gazebo UR5 through IK + joint-trajectory control.

Contract kept intentionally strict:
- action layout: [dx, dy, dz, droll, dpitch, dyaw, gripper]
- translation scale: 0.016 m / action unit
- rotation scale: 0.2 rad / action unit
- delta integration base: commanded EE pose
- Gazebo startup pose: fixed UR5 joint preset that matches the LIBERO UR5e reset pose

Outputs:
- run-specific logs under `outputs/gazebo/<run_name>_*`
- single overwritten action trace at `outputs/latest_policy_actions.jsonl`
  for later real-UR5 transmission / fast replay debugging
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import gymnasium as gym
import numpy as np
import torch

def _prepend_python_path(path_str: str) -> None:
    if path_str not in sys.path and os.path.isdir(path_str):
        sys.path.insert(0, path_str)


def _candidate_python_site_dirs(prefix: str) -> list[str]:
    pyver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return [
        os.path.join(prefix, "lib", pyver, "site-packages"),
        os.path.join(prefix, "local", "lib", pyver, "dist-packages"),
        os.path.join(prefix, "lib", pyver, "dist-packages"),
    ]


def _inject_common_python_paths() -> None:
    base_paths = [
        "/workspace/lerobot/src",
        "/workspace/sim_libero/lerobot-libero",
        "/opt/venv/lib/python3.10/site-packages",
        "/opt/venv/lib/python3.10/site-packages/cmeel.prefix/lib/python3.10/site-packages",
        "/workspace/ros2_ws/install/lib/python3.10/site-packages",
        "/workspace/ros2_ws/install/local/lib/python3.10/dist-packages",
    ]
    for path_str in base_paths:
        _prepend_python_path(path_str)

    prefixes: list[str] = []
    for env_name in ("AMENT_PREFIX_PATH", "COLCON_PREFIX_PATH"):
        raw = os.environ.get(env_name, "")
        if not raw:
            continue
        for item in raw.split(":"):
            item = item.strip()
            if item and item not in prefixes:
                prefixes.append(item)
    for prefix in prefixes + ["/opt/ros/humble", "/workspace/ros2_ws/install"]:
        for site_dir in _candidate_python_site_dirs(prefix):
            _prepend_python_path(site_dir)


# Keep imports robust when launched from plain shells, even when the caller
# overrides PYTHONPATH and drops the ROS/dist-package entries from setup.bash.
_inject_common_python_paths()

try:
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from control_msgs.action import FollowJointTrajectory, GripperCommand
    from gazebo_msgs.msg import EntityState
    from gazebo_msgs.srv import GetEntityState, SetEntityState
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    try:
        from linkattacher_msgs.srv import AttachLink, DetachLink
    except Exception:
        AttachLink = None
        DetachLink = None
except Exception as exc:  # pragma: no cover - runtime dependency
    raise RuntimeError(
        "ROS2 Python dependencies are missing. Source ROS2 and install runtime deps before running this script."
    ) from exc

try:
    from cv_bridge import CvBridge
except Exception:
    CvBridge = None

try:
    import pinocchio as pin
except Exception as exc:  # pragma: no cover - optional dependency
    pin = None
    _PIN_IMPORT_ERROR = exc

from lerobot.envs.factory import make_env, make_env_config, make_env_pre_post_processors
from lerobot.envs.utils import close_envs, preprocess_observation
from lerobot.policies.factory import make_policy, make_policy_config, make_pre_post_processors
from lerobot.scripts.lerobot_sync_tabletop_digital_twin import (
    apply_layout_snapshot_to_libero_env,
    capture_layout_snapshot_from_camera,
)
from lerobot.scripts.lerobot_run_smolvla import (
    _coerce_feature_maps,
    _load_repo_config_json,
    _patch_cfg_from_repo_json,
    _safe_setattr,
    resolve_model_dir,
)
from lerobot.utils.utils import get_safe_torch_device


UR5_DEFAULT_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

GRIPPER_DEFAULT_JOINTS = [
    "robotiq_85_left_knuckle_joint",
    "robotiq_85_right_knuckle_joint",
]

# robosuite.models.robots.manipulators.ur5e_robot.UR5e.init_qpos
UR5E_LIBERO_DEFAULT_INIT_QPOS = [-0.47, -1.735, 2.48, -2.275, -1.59, -1.991]

# Gazebo ros2_control startup joint state from ros2_ws/src/ros2srrc_robots/ur5/urdf/ur5_ros2control.xacro
UR5_GAZEBO_STARTUP_QPOS = [-0.261, -1.677, 2.087, -1.937, -1.581, -1.782]

# Verified project-local UR5 Gazebo joint preset that matches the current
# LIBERO UR5e reset `tool0` pose for `libero_ur5_cube_sorting` under the
# `ur5_robotiq_2f85_with_cams.urdf.xacro` model.
UR5_GAZEBO_MATCHED_LIBERO_START_QPOS = [
    0.420388076582699,
    -3.539260814713091,
    1.9501302305413324,
    0.05894603886087942,
    -1.551162746322047,
    -1.1014009159833484,
]

# Empirically stable open / closed anchors for LIBERO's 8D observation.state
# gripper_qpos on this UR5e + Robotiq task setup. The Gazebo bridge uses these
# to mirror the executed LIBERO gripper state instead of reconstructing the
# gripper purely from the raw action sign.
LIBERO_GRIPPER_QPOS_OPEN = np.array([-0.0273, -0.2620], dtype=np.float64)
LIBERO_GRIPPER_QPOS_CLOSED = np.array([0.4003, -0.5129], dtype=np.float64)

GAZEBO_TABLE_CENTER_X = 0.66
GAZEBO_TABLE_CENTER_Y = 0.0
# Layout snapshots are stored in the LIBERO tabletop task frame, not in the raw
# Gazebo world frame. LIBERO's `robot0_eef_pos` is the Robosuite grip site
# between the fingers, not the UR flange (`tool0`). Spawning objects from the
# matched Gazebo `tool0` frame places the cubes too close to the hand, so the
# gripper / palm sweeps the source cube sideways before the intended close
# phase. The correct spawn transform is the measured LIBERO->Gazebo translation
# of the fingertip midpoint at the matched startup pose.
GAZEBO_LAYOUT_TRANSLATION_X = 0.7153095929343543
GAZEBO_LAYOUT_TRANSLATION_Y = -0.023201192846517248
GAZEBO_BIN_BASE_THICKNESS = 0.004
GAZEBO_CUBE_SIZE = 0.057


def _resolve_target_table_model_sdf() -> Path:
    rel = Path("ros2_ws") / "src" / "lerobot_ur5_sim" / "models" / "target_table" / "model.sdf"
    for base in Path(__file__).resolve().parents:
        candidate = base / rel
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Unable to locate Gazebo target table model from {__file__}")


def _load_gazebo_table_geometry() -> tuple[float, float, float]:
    model_sdf = _resolve_target_table_model_sdf()
    if not model_sdf.is_file():
        raise FileNotFoundError(f"Missing Gazebo target table model: {model_sdf}")
    root = ET.fromstring(model_sdf.read_text(encoding="utf-8"))
    collision = root.find(".//collision[@name='table_top_collision']")
    if collision is None:
        raise ValueError(f"Missing table_top_collision in {model_sdf}")
    pose_node = collision.find("pose")
    size_node = collision.find("./geometry/box/size")
    if pose_node is None or size_node is None or not pose_node.text or not size_node.text:
        raise ValueError(f"Incomplete tabletop pose/size in {model_sdf}")
    pose_vals = [float(v) for v in pose_node.text.split()]
    size_vals = [float(v) for v in size_node.text.split()]
    if len(pose_vals) < 3 or len(size_vals) < 3:
        raise ValueError(f"Unexpected tabletop pose/size format in {model_sdf}")
    center_z = float(pose_vals[2])
    size_x = float(size_vals[0])
    size_y = float(size_vals[1])
    size_z = float(size_vals[2])
    top_z = center_z + (0.5 * size_z)
    return top_z, size_x, size_y


GAZEBO_TABLE_TOP_Z, GAZEBO_TABLE_SIZE_X, GAZEBO_TABLE_SIZE_Y = _load_gazebo_table_geometry()
GAZEBO_BIN_BASE_Z = GAZEBO_TABLE_TOP_Z + (0.5 * GAZEBO_BIN_BASE_THICKNESS)
GAZEBO_CUBE_CENTER_Z = GAZEBO_TABLE_TOP_Z + (0.5 * GAZEBO_CUBE_SIZE)
GAZEBO_ATTACH_LINK = "EE_robotiq_2f85"
# Keep the link-attach snap centered at the fingertip midpoint. Biasing toward
# the palm makes the welded cube look offset from the finger pocket instead of
# clamped between the fingers.
GAZEBO_ATTACH_SNAP_PALM_OFFSET_M = 0.0
STATE_RENDER_TABLE_CENTER_X = 0.0
STATE_RENDER_TABLE_CENTER_Y = 0.0
LIBERO_AGENTVIEW_CAM_POS = np.array([0.70, 0.0, 1.70], dtype=np.float64)
LIBERO_AGENTVIEW_CAM_QUAT_WXYZ = np.array(
    [0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349], dtype=np.float64
)
STATE_RENDER_CAM_POS = LIBERO_AGENTVIEW_CAM_POS.copy()
STATE_RENDER_CAM_TARGET = np.array([-0.077998372, 0.0, 1.071733611], dtype=np.float64)
STATE_RENDER_CAM_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)
SYSTEM_QT_PLUGIN_PATH = "/usr/lib/x86_64-linux-gnu/qt5/plugins"
SYSTEM_QT_PLATFORM_PLUGIN_PATH = "/usr/lib/x86_64-linux-gnu/qt5/plugins/platforms"


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class Pose:
    pos: np.ndarray
    rot: np.ndarray


@dataclass
class RosActionDebug:
    ik_success: bool
    delta_pos_world_m: list[float]
    delta_rot_axis_angle_rad: list[float]
    target_pos_world_m: list[float]
    target_quat_xyzw: list[float]
    gripper_action: float
    gripper_target: Optional[float]
    gripper_sent: bool
    ik_scale: float
    q_current: list[float]
    q_target: Optional[list[float]]


@dataclass
class TrajectoryTrackingDebug:
    libero_pose_pos: list[float]
    libero_next_pose_pos: list[float]
    libero_next_pose_quat_xyzw: list[float]
    gazebo_target_pos: list[float]
    gazebo_target_quat_xyzw: list[float]
    gazebo_pose_pos: list[float]
    gazebo_pose_quat_xyzw: list[float]
    absolute_pos_err_m: float
    absolute_rot_err_rad: float
    gazebo_observed_delta_pos_m: list[float]
    gazebo_observed_delta_rot_axis_angle_rad: list[float]
    libero_observed_delta_pos_m: list[float]
    libero_observed_delta_rot_axis_angle_rad: list[float]
    delta_pos_err_m: float
    delta_rot_err_rad: float


@dataclass
class ReplayStep:
    step: int
    target_pos_world_m: np.ndarray
    target_quat_xyzw: np.ndarray
    target_joint_values: Optional[np.ndarray]
    gripper_action: float
    gripper_target: Optional[float]
    libero_next_gripper_qpos: Optional[np.ndarray]


@dataclass
class StartupAlignmentDebug:
    startup_joints: list[float]
    libero_start_joints: list[float]
    gazebo_start_joints: list[float]
    startup_joint_l2_err_rad: float
    startup_joint_linf_err_rad: float
    libero_start_pos: list[float]
    libero_start_quat_xyzw: list[float]
    nominal_gazebo_start_pos: list[float]
    nominal_gazebo_start_quat_xyzw: list[float]
    actual_gazebo_start_pos: list[float]
    actual_gazebo_start_quat_xyzw: list[float]
    nominal_vs_libero_pos_err_m: float
    nominal_vs_libero_rot_err_rad: float
    actual_vs_nominal_pos_err_m: float
    actual_vs_nominal_rot_err_rad: float
    actual_vs_libero_pos_err_m: float
    actual_vs_libero_rot_err_rad: float
    frame_align_rotation_mode: str
    frame_align_rot: list[list[float]]
    frame_translation: list[float]


@dataclass
class LayoutSnapshot:
    bins_xy: dict[str, list[float]]
    cubes_xy: dict[str, list[float]]
    layout_meta: dict[str, Any]


@dataclass
class GraspAssistDebug:
    enabled: bool
    source_entity_name: str | None
    attached_entity_name: str | None
    state: str
    grasp_center_world_m: list[float] | None
    candidate_cube_world_m: list[float] | None
    distance_to_cube_m: float | None


def _build_world_to_camera_rotation(cam_pos: np.ndarray, target: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    cam_pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up_hint = np.asarray(up_hint, dtype=np.float64).reshape(3)
    z_axis = target - cam_pos
    z_axis /= (np.linalg.norm(z_axis) + 1e-12)
    x_axis = np.cross(z_axis, up_hint)
    x_axis /= (np.linalg.norm(x_axis) + 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= (np.linalg.norm(y_axis) + 1e-12)
    return np.stack([x_axis, -y_axis, z_axis], axis=0)


class GazeboStateRenderer:
    def __init__(
        self,
        *,
        bridge: "UR5GazeboActionBridge",
        layout_snapshot: LayoutSnapshot | None,
        reference_pose: Pose | None = None,
        world_to_render_rot: np.ndarray | None = None,
        world_to_render_translation: np.ndarray | None = None,
        width: int = 640,
        height: int = 480,
        hfov_rad: float = 0.90,
    ) -> None:
        self.bridge = bridge
        self.layout_snapshot = layout_snapshot
        self.width = int(width)
        self.height = int(height)
        self.fx = (0.5 * float(self.width)) / np.tan(float(hfov_rad) * 0.5)
        self.fy = self.fx
        self.cx = 0.5 * float(self.width - 1)
        self.cy = 0.5 * float(self.height - 1)
        self.cam_pos = STATE_RENDER_CAM_POS.copy()
        self.cam_target = STATE_RENDER_CAM_TARGET.copy()
        self.cam_up = STATE_RENDER_CAM_UP.copy()
        self.world_to_render_rot = (
            np.asarray(world_to_render_rot, dtype=np.float64).reshape(3, 3).copy()
            if world_to_render_rot is not None
            else np.eye(3, dtype=np.float64)
        )
        self.world_to_render_translation = (
            np.asarray(world_to_render_translation, dtype=np.float64).reshape(3).copy()
            if world_to_render_translation is not None
            else np.zeros(3, dtype=np.float64)
        )
        if reference_pose is not None and layout_snapshot is not None:
            object_points: list[np.ndarray] = [np.asarray(reference_pose.pos, dtype=np.float64)]
            for xy in layout_snapshot.bins_xy.values():
                object_points.append(np.array([float(xy[0]), float(xy[1]), GAZEBO_TABLE_TOP_Z + 0.03], dtype=np.float64))
            for xy in layout_snapshot.cubes_xy.values():
                object_points.append(np.array([float(xy[0]), float(xy[1]), GAZEBO_CUBE_CENTER_Z], dtype=np.float64))
            object_centroid = np.mean(np.stack(object_points, axis=0), axis=0)
            self.cam_pos[1] += float(np.clip(0.20 * object_centroid[1], -0.03, 0.03))
            self.cam_target[1] = float(np.clip(0.20 * object_centroid[1], -0.03, 0.03))
        self.rot_cw = _build_world_to_camera_rotation(self.cam_pos, self.cam_target, self.cam_up)
        self.pin_model = bridge.pin_model
        self.pin_data = self.pin_model.createData()
        self.frame_name_to_id = {str(f.name): int(i) for i, f in enumerate(self.pin_model.frames)}
        self.link_chain = [
            name
            for name in [
                "base_link",
                "shoulder_link",
                "upper_arm_link",
                "forearm_link",
                "wrist_1_link",
                "wrist_2_link",
                "wrist_3_link",
                "flange",
                "tool0",
            ]
            if name in self.frame_name_to_id
        ]
        self.gripper_frames = [
            name
            for name in [
                "robotiq_85_left_knuckle_link",
                "robotiq_85_left_finger_tip_link",
                "robotiq_85_right_knuckle_link",
                "robotiq_85_right_finger_tip_link",
            ]
            if name in self.frame_name_to_id
        ]

    def _project(self, point_world: np.ndarray) -> tuple[int, int] | None:
        pw = np.asarray(point_world, dtype=np.float64).reshape(3)
        pc = self.rot_cw @ (pw - self.cam_pos)
        if float(pc[2]) <= 1e-4:
            return None
        u = (self.fx * (pc[0] / pc[2])) + self.cx
        v = (self.fy * (pc[1] / pc[2])) + self.cy
        return int(round(u)), int(round(v))

    def _project_poly(self, points_world: list[np.ndarray]) -> np.ndarray | None:
        pts = []
        for p in points_world:
            uv = self._project(p)
            if uv is None:
                return None
            pts.append(uv)
        return np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)

    def _draw_polygon(self, canvas: np.ndarray, pts: np.ndarray | None, color: tuple[int, int, int], *, fill: bool, thickness: int = 2) -> None:
        if pts is None:
            return
        import cv2  # type: ignore
        if fill:
            cv2.fillConvexPoly(canvas, pts.reshape(-1, 2), color)
        else:
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)

    def _draw_table(self, canvas: np.ndarray) -> None:
        import cv2  # type: ignore
        z = GAZEBO_TABLE_TOP_Z + 0.001
        hx = 0.5 * GAZEBO_TABLE_SIZE_X
        hy = 0.5 * GAZEBO_TABLE_SIZE_Y
        corners = [
            np.array([STATE_RENDER_TABLE_CENTER_X - hx, STATE_RENDER_TABLE_CENTER_Y - hy, z], dtype=np.float64),
            np.array([STATE_RENDER_TABLE_CENTER_X + hx, STATE_RENDER_TABLE_CENTER_Y - hy, z], dtype=np.float64),
            np.array([STATE_RENDER_TABLE_CENTER_X + hx, STATE_RENDER_TABLE_CENTER_Y + hy, z], dtype=np.float64),
            np.array([STATE_RENDER_TABLE_CENTER_X - hx, STATE_RENDER_TABLE_CENTER_Y + hy, z], dtype=np.float64),
        ]
        poly = self._project_poly(corners)
        self._draw_polygon(canvas, poly, (210, 228, 244), fill=True)
        self._draw_polygon(canvas, poly, (170, 190, 210), fill=False, thickness=2)
        if poly is not None:
            cv2.putText(canvas, "Gazebo state render", (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (70, 70, 70), 2, cv2.LINE_AA)

    def _box_corners(self, center: np.ndarray, size_xyz: tuple[float, float, float]) -> list[np.ndarray]:
        sx, sy, sz = size_xyz
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        cx, cy, cz = center.tolist()
        return [
            np.array([cx - hx, cy - hy, cz - hz], dtype=np.float64),
            np.array([cx + hx, cy - hy, cz - hz], dtype=np.float64),
            np.array([cx + hx, cy + hy, cz - hz], dtype=np.float64),
            np.array([cx - hx, cy + hy, cz - hz], dtype=np.float64),
            np.array([cx - hx, cy - hy, cz + hz], dtype=np.float64),
            np.array([cx + hx, cy - hy, cz + hz], dtype=np.float64),
            np.array([cx + hx, cy + hy, cz + hz], dtype=np.float64),
            np.array([cx - hx, cy + hy, cz + hz], dtype=np.float64),
        ]

    def _draw_box_edges(self, canvas: np.ndarray, corners: list[np.ndarray], color: tuple[int, int, int], thickness: int = 2) -> None:
        import cv2  # type: ignore
        projected = [self._project(c) for c in corners]
        if any(p is None for p in projected):
            return
        pts = [tuple(int(v) for v in p) for p in projected if p is not None]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for i, j in edges:
            cv2.line(canvas, pts[i], pts[j], color, thickness, cv2.LINE_AA)
        top = np.asarray([pts[i] for i in [4, 5, 6, 7]], dtype=np.int32).reshape(-1, 1, 2)
        overlay = canvas.copy()
        cv2.fillConvexPoly(overlay, top.reshape(-1, 2), color)
        cv2.addWeighted(overlay, 0.20, canvas, 0.80, 0.0, dst=canvas)

    def _draw_bin(self, canvas: np.ndarray, xy: list[float], color_name: str) -> None:
        color = (60, 220, 80) if color_name == "green" else (80, 80, 235)
        center = np.array([float(xy[0]), float(xy[1]), GAZEBO_BIN_BASE_Z + 0.02], dtype=np.float64)
        self._draw_box_edges(canvas, self._box_corners(center, (0.150, 0.150, 0.040)), color, thickness=2)

    def _draw_cube(self, canvas: np.ndarray, xy: list[float], color_name: str) -> None:
        color = (60, 220, 80) if color_name == "green" else (80, 80, 235)
        center = np.array([float(xy[0]), float(xy[1]), GAZEBO_CUBE_CENTER_Z], dtype=np.float64)
        self._draw_box_edges(canvas, self._box_corners(center, (0.057, 0.057, 0.057)), color, thickness=2)

    def _draw_objects(self, canvas: np.ndarray) -> None:
        if self.layout_snapshot is None:
            return
        for name, xy in sorted(self.layout_snapshot.bins_xy.items()):
            self._draw_bin(canvas, xy, _model_color_from_name(name))
        for name, xy in sorted(self.layout_snapshot.cubes_xy.items()):
            attached_center_world = self.bridge.get_attached_entity_center_world(str(name))
            if attached_center_world is None:
                self._draw_cube(canvas, xy, _model_color_from_name(name))
                continue
            color = (60, 220, 80) if _model_color_from_name(name) == "green" else (80, 80, 235)
            center = (self.world_to_render_rot @ np.asarray(attached_center_world, dtype=np.float64)) + self.world_to_render_translation
            self._draw_box_edges(canvas, self._box_corners(center, (0.057, 0.057, 0.057)), color, thickness=2)

    def _frame_translation(self, frame_name: str) -> np.ndarray | None:
        fid = self.frame_name_to_id.get(str(frame_name))
        if fid is None:
            return None
        pw = np.asarray(self.pin_data.oMf[fid].translation, dtype=np.float64).copy()
        return (self.world_to_render_rot @ pw) + self.world_to_render_translation

    def _draw_robot(self, canvas: np.ndarray, q: np.ndarray) -> None:
        import cv2  # type: ignore
        pin.forwardKinematics(self.pin_model, self.pin_data, q)
        pin.updateFramePlacements(self.pin_model, self.pin_data)
        pts_world = [self._frame_translation(name) for name in self.link_chain]
        pts = [self._project(p) if p is not None else None for p in pts_world]
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            if a is None or b is None:
                continue
            cv2.line(canvas, a, b, (110, 110, 110), 16, cv2.LINE_AA)
            cv2.line(canvas, a, b, (165, 175, 185), 10, cv2.LINE_AA)
        for p in pts:
            if p is None:
                continue
            cv2.circle(canvas, p, 11, (210, 220, 230), -1, cv2.LINE_AA)
            cv2.circle(canvas, p, 11, (135, 145, 155), 2, cv2.LINE_AA)
        if len(self.gripper_frames) >= 4:
            grip_pts = [self._project(self._frame_translation(name)) for name in self.gripper_frames]
            for i in range(0, len(grip_pts), 2):
                a = grip_pts[i]
                b = grip_pts[i + 1] if (i + 1) < len(grip_pts) else None
                if a is None or b is None:
                    continue
                cv2.line(canvas, a, b, (35, 35, 35), 5, cv2.LINE_AA)
            left_tip = grip_pts[1] if len(grip_pts) > 1 else None
            right_tip = grip_pts[3] if len(grip_pts) > 3 else None
            if left_tip is not None and right_tip is not None:
                cv2.line(canvas, left_tip, right_tip, (20, 20, 20), 3, cv2.LINE_AA)

    def render_from_joint_state(self, joint_state: JointState) -> np.ndarray:
        q = self.bridge.extract_full_q(joint_state)
        canvas = np.full((self.height, self.width, 3), 216, dtype=np.uint8)
        self._draw_table(canvas)
        self._draw_objects(canvas)
        self._draw_robot(canvas, q)
        return canvas

    def render_current(self, *, timeout_sec: float = 0.2) -> np.ndarray | None:
        try:
            js = self.bridge.wait_for_joint_state(timeout_sec=timeout_sec, fresh_after_ns=None, allow_stale=True)
        except Exception:
            return None
        return self.render_from_joint_state(js)


class _ExecutorThread:
    def __init__(self, node: Node):
        self._executor = MultiThreadedExecutor(num_threads=2)
        self._executor.add_node(node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def shutdown(self) -> None:
        try:
            self._executor.shutdown()
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _jsonable(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, np.generic):
        return _jsonable(x.item())
    if isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if is_dataclass(x):
        return _jsonable(asdict(x))
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if hasattr(x, "to_dict"):
        try:
            return _jsonable(x.to_dict())
        except Exception:
            pass
    if hasattr(x, "__dict__"):
        try:
            return {k: _jsonable(v) for k, v in vars(x).items()}
        except Exception:
            pass
    return repr(x)


def _setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(str(log_path), mode="w", encoding="utf-8"),
        ],
        force=True,
    )


def _make_run_dir(outdir: Path, run_name: str) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = outdir / f"{run_name}_{ts}_{_now_ms()}"
    run_dir = base
    i = 1
    while run_dir.exists():
        run_dir = Path(str(base) + f"_{i}")
        i += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _parse_bool(val: str | bool) -> bool:
    if isinstance(val, bool):
        return bool(val)
    v = str(val).strip().lower()
    if v in {"true", "1", "yes", "y"}:
        return True
    if v in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {val}")


def _parse_float_list(val: str) -> list[float]:
    out = []
    for part in str(val).split(","):
        part = part.strip()
        if not part:
            continue
        x = float(part)
        if x <= 0.0:
            raise ValueError(f"All scales must be > 0.0, got {x}.")
        out.append(x)
    if not out:
        raise ValueError("Expected at least one float scale value.")
    seen = set()
    uniq = []
    for x in out:
        if x in seen:
            continue
        seen.add(x)
        uniq.append(x)
    return uniq


def _parse_joint_values(val: str, expected: int) -> list[float]:
    vals = []
    for part in str(val).split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(float(part))
    if len(vals) != int(expected):
        raise ValueError(f"Expected {expected} joint values, got {len(vals)} from '{val}'.")
    return [float(v) for v in vals]


def _normalize_cli_tokens(argv: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = str(argv[i])
        if tok in {"--startup-joints", "--ur5e-init-joints"} and (i + 1) < len(argv):
            nxt = str(argv[i + 1]).strip()
            if ("," in nxt) and re.match(r"^-?\d", nxt):
                out.append(f"{tok}={nxt}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


def _proc_running_exact(name: str) -> bool:
    return (
        subprocess.run(
            ["pgrep", "-x", str(name)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    )


def _terminate_exact_processes(names: list[str], sig: str = "TERM") -> None:
    for name in names:
        try:
            subprocess.run(
                ["pkill", f"-{sig}", "-x", str(name)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except Exception:
            pass


def _terminate_cmdline_processes(patterns: list[str], sig: str = "TERM") -> None:
    for pattern in patterns:
        try:
            subprocess.run(
                ["pkill", f"-{sig}", "-f", str(pattern)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except Exception:
            pass


def _wait_for_proc_state(name: str, should_be_running: bool, timeout_sec: float) -> bool:
    t0 = time.time()
    while (time.time() - t0) < float(timeout_sec):
        running = _proc_running_exact(name)
        if running == bool(should_be_running):
            return True
        time.sleep(0.05)
    return _proc_running_exact(name) == bool(should_be_running)


def _start_gzclient(run_dir: Path, *, log_fh: Any | None = None) -> subprocess.Popen | None:
    if not os.environ.get("DISPLAY", "").strip():
        logging.warning("DISPLAY is not set; skipping gzclient launch.")
        return None
    env = os.environ.copy()
    env["QT_X11_NO_MITSHM"] = env.get("QT_X11_NO_MITSHM", "1")
    env["XDG_RUNTIME_DIR"] = env.get("XDG_RUNTIME_DIR", "/tmp/runtime-root")
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["MESA_LOADER_DRIVER_OVERRIDE"] = "llvmpipe"
    env["LIBGL_DRI3_DISABLE"] = "1"
    env["QT_QPA_PLATFORM"] = "xcb"
    if os.path.isdir(SYSTEM_QT_PLUGIN_PATH):
        env["QT_PLUGIN_PATH"] = SYSTEM_QT_PLUGIN_PATH
    if os.path.isdir(SYSTEM_QT_PLATFORM_PLUGIN_PATH):
        env["QT_QPA_PLATFORM_PLUGIN_PATH"] = SYSTEM_QT_PLATFORM_PLUGIN_PATH
    env.pop("QT_QPA_FONTDIR", None)
    env.pop("PYTHONHOME", None)
    log_path = run_dir / "gazebo_launch.log"
    cmd = "".join(
        [
            'unset QT_QPA_FONTDIR PYTHONHOME; ',
            f'export QT_X11_NO_MITSHM="{env["QT_X11_NO_MITSHM"]}"; ',
            f'export XDG_RUNTIME_DIR="{env["XDG_RUNTIME_DIR"]}"; ',
            'export LIBGL_ALWAYS_SOFTWARE=1; ',
            'export MESA_LOADER_DRIVER_OVERRIDE=llvmpipe; ',
            'export LIBGL_DRI3_DISABLE=1; ',
            'export QT_QPA_PLATFORM=xcb; ',
            (f'export QT_PLUGIN_PATH="{SYSTEM_QT_PLUGIN_PATH}"; ' if os.path.isdir(SYSTEM_QT_PLUGIN_PATH) else ""),
            (
                f'export QT_QPA_PLATFORM_PLUGIN_PATH="{SYSTEM_QT_PLATFORM_PLUGIN_PATH}"; '
                if os.path.isdir(SYSTEM_QT_PLATFORM_PLUGIN_PATH)
                else ""
            ),
            f'nohup gzclient --verbose >> "{log_path}" 2>&1 < /dev/null & echo $!',
        ]
    )
    try:
        pid_text = subprocess.check_output(["bash", "-lc", cmd], env=env, text=True).strip()
    except Exception as exc:
        logging.warning("Failed to launch detached gzclient: %s", exc)
        return None
    pid = int(pid_text) if pid_text.isdigit() else -1
    proc = None
    logging.info("Launched detached standalone gzclient (pid=%s).", pid)
    return proc


def _ensure_gzclient(args: argparse.Namespace, run_dir: Path, *, log_fh: Any | None = None) -> subprocess.Popen | None:
    gui_requested = bool(_parse_bool(args.gazebo_gui)) and (not bool(_parse_bool(args.gazebo_headless)))
    if not gui_requested:
        return None
    if _proc_running_exact("gzclient"):
        logging.info("Detected existing gzclient; reusing GUI.")
        return None
    proc = _start_gzclient(run_dir, log_fh=log_fh)
    if proc is None and (not _proc_running_exact("gzclient")):
        return None
    time.sleep(3.0)
    if _proc_running_exact("gzclient"):
        return proc
    logging.warning("Standalone gzclient exited early; retrying once.")
    proc = _start_gzclient(run_dir, log_fh=log_fh)
    time.sleep(3.0)
    if not _proc_running_exact("gzclient"):
        logging.warning("Standalone gzclient still not alive after retry.")
    return proc


def _infer_workspace_owner_uid_gid() -> tuple[int | None, int | None]:
    env_uid = os.environ.get("HOST_UID", "").strip()
    env_gid = os.environ.get("HOST_GID", "").strip()
    if env_uid and env_gid:
        try:
            return int(env_uid), int(env_gid)
        except Exception:
            pass
    try:
        st = os.stat("/workspace")
        if st.st_uid == 0 and st.st_gid == 0:
            return None, None
        return int(st.st_uid), int(st.st_gid)
    except Exception:
        return None, None


def _fix_tree_permissions(path: Path, uid: int | None, gid: int | None) -> None:
    if not path.exists():
        return
    for root, dirs, files in os.walk(path):
        root_path = Path(root)
        try:
            os.chmod(root_path, 0o775)
        except Exception:
            pass
        if uid is not None and gid is not None:
            try:
                os.chown(root_path, uid, gid)
            except Exception:
                pass
        for d in dirs:
            p = root_path / d
            try:
                os.chmod(p, 0o775)
            except Exception:
                pass
            if uid is not None and gid is not None:
                try:
                    os.chown(p, uid, gid)
                except Exception:
                    pass
        for f in files:
            p = root_path / f
            try:
                os.chmod(p, 0o664)
            except Exception:
                pass
            if uid is not None and gid is not None:
                try:
                    os.chown(p, uid, gid)
                except Exception:
                    pass


def _axis_angle_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = rotvec / theta
    kx, ky, kz = k
    K = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    eye = np.eye(3, dtype=np.float64)
    return eye + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _rot_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    m = rot
    t = np.trace(m)
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    return q / (np.linalg.norm(q) + 1e-12)


def _quat_xyzw_to_rot(quat_xyzw: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = quat_xyzw
    n = float(np.linalg.norm(quat_xyzw))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = (quat_xyzw / n).tolist()
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz
    return np.asarray(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _matrix_to_axis_angle(rot: np.ndarray) -> np.ndarray:
    cos_theta = (np.trace(rot) - 1.0) * 0.5
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-9:
        return np.zeros(3, dtype=np.float64)
    skew = (rot - rot.T) / (2.0 * np.sin(theta))
    axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)
    return axis * theta


def _rot_error_rad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(_matrix_to_axis_angle(a.T @ b)))


def _pose_error(reference: Pose, actual: Pose) -> tuple[float, float]:
    return float(np.linalg.norm(actual.pos - reference.pos)), float(_rot_error_rad(reference.rot, actual.rot))


def _extract_pose_from_obs(obs: Mapping[str, Any], env_index: int = 0) -> Pose:
    robot_state = obs.get("robot_state")
    if not isinstance(robot_state, Mapping):
        raise KeyError("Observation does not include robot_state.")
    eef = robot_state.get("eef")
    if not isinstance(eef, Mapping):
        raise KeyError("Observation robot_state does not include eef.")
    pos_arr = np.asarray(eef.get("pos"), dtype=np.float64)
    pos = pos_arr[env_index] if pos_arr.ndim == 2 else pos_arr
    if "mat" in eef and eef.get("mat") is not None:
        rot_arr = np.asarray(eef.get("mat"), dtype=np.float64)
        rot = rot_arr[env_index] if rot_arr.ndim == 3 else rot_arr
    else:
        quat_arr = np.asarray(eef.get("quat"), dtype=np.float64)
        quat = quat_arr[env_index] if quat_arr.ndim == 2 else quat_arr
        rot = _quat_xyzw_to_rot(quat)
    return Pose(pos=np.asarray(pos, dtype=np.float64), rot=np.asarray(rot, dtype=np.float64))


def _pose_from_state_vec(state_vec: np.ndarray) -> Pose:
    s = np.asarray(state_vec, dtype=np.float64).reshape(-1)
    if s.shape[0] < 6:
        raise ValueError(f"Expected observation.state with at least 6 dims, got {s.shape[0]}")
    pos = s[:3]
    rot = _axis_angle_to_matrix(s[3:6])
    return Pose(pos=np.asarray(pos, dtype=np.float64), rot=np.asarray(rot, dtype=np.float64))


def _extract_libero_gripper_qpos_from_state_vec(state_vec: np.ndarray) -> np.ndarray:
    s = np.asarray(state_vec, dtype=np.float64).reshape(-1)
    if s.shape[0] < 8:
        raise ValueError(f"Expected observation.state with at least 8 dims for gripper qpos, got {s.shape[0]}")
    return s[6:8].copy()


def _normalized_gripper_closure_from_libero_qpos(
    gripper_qpos: np.ndarray,
    *,
    open_qpos: np.ndarray | None = None,
    closed_qpos: np.ndarray | None = None,
) -> float:
    q = np.asarray(gripper_qpos, dtype=np.float64).reshape(-1)[:2]
    open_ref = np.asarray(LIBERO_GRIPPER_QPOS_OPEN if open_qpos is None else open_qpos, dtype=np.float64).reshape(-1)[:2]
    closed_ref = np.asarray(LIBERO_GRIPPER_QPOS_CLOSED if closed_qpos is None else closed_qpos, dtype=np.float64).reshape(-1)[:2]
    alphas: list[float] = []
    for cur, q_open, q_closed in zip(q, open_ref, closed_ref):
        denom = float(q_closed - q_open)
        if abs(denom) < 1e-8:
            continue
        alphas.append((float(cur) - float(q_open)) / denom)
    if not alphas:
        return 0.0
    return float(np.clip(float(np.mean(alphas)), 0.0, 1.0))


def _gazebo_gripper_target_from_libero_qpos(
    gripper_qpos: np.ndarray,
    *,
    gazebo_open: float,
    gazebo_closed: float,
    open_qpos: np.ndarray | None = None,
    closed_qpos: np.ndarray | None = None,
) -> float:
    alpha = _normalized_gripper_closure_from_libero_qpos(
        gripper_qpos,
        open_qpos=open_qpos,
        closed_qpos=closed_qpos,
    )
    return float(gazebo_open + alpha * (gazebo_closed - gazebo_open))


def _extract_joint_pos_from_obs(obs: Mapping[str, Any], env_index: int = 0) -> np.ndarray:
    robot_state = obs.get("robot_state")
    if not isinstance(robot_state, Mapping):
        raise KeyError("Observation does not include robot_state.")
    joints = robot_state.get("joints")
    if not isinstance(joints, Mapping):
        raise KeyError("Observation robot_state does not include joints.")
    pos_arr = np.asarray(joints.get("pos"), dtype=np.float64)
    pos = pos_arr[env_index] if pos_arr.ndim == 2 else pos_arr
    pos = np.asarray(pos, dtype=np.float64).reshape(-1)
    if pos.shape[0] < len(UR5_DEFAULT_JOINTS):
        raise ValueError(
            f"Expected at least {len(UR5_DEFAULT_JOINTS)} robot joints in observation; got shape {pos.shape}"
        )
    return pos[: len(UR5_DEFAULT_JOINTS)].copy()


def _pick_pixel_key(video_camera: str, pixels_dict: Mapping[str, Any]) -> str:
    if video_camera in pixels_dict:
        return video_camera
    mapping = {
        "agentview_image": "image",
        "robot0_eye_in_hand_image": "image2",
    }
    if video_camera in mapping and mapping[video_camera] in pixels_dict:
        return mapping[video_camera]
    keys = list(pixels_dict.keys())
    if len(keys) == 1:
        return str(keys[0])
    raise KeyError(f"Cannot map --video-camera '{video_camera}' to pixels keys {keys}")


def _frame_from_obs(obs: Mapping[str, Any], pixel_key: str, env_index: int, rotate_deg: int) -> np.ndarray:
    frame = np.asarray(obs["pixels"][pixel_key])
    if frame.ndim == 4:
        frame = frame[env_index]
    if frame.ndim == 3 and frame.shape[0] == 3 and frame.shape[-1] != 3:
        frame = np.transpose(frame, (1, 2, 0))
    if frame.dtype != np.uint8:
        if np.issubdtype(frame.dtype, np.floating):
            frame = np.clip(frame * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 frame for video; got {frame.shape}")
    rotate_deg = int(rotate_deg) % 360
    if rotate_deg not in (0, 90, 180, 270):
        raise ValueError(f"--video-rotate must be 0, 90, 180, or 270. Got {rotate_deg}.")
    if rotate_deg:
        frame = np.rot90(frame, k=(rotate_deg // 90)).copy()
    return frame


def _rotate_rgb(frame: np.ndarray, rotate_deg: int) -> np.ndarray:
    rotate_deg = int(rotate_deg) % 360
    if rotate_deg not in (0, 90, 180, 270):
        raise ValueError(f"Rotation must be 0, 90, 180, or 270. Got {rotate_deg}.")
    if rotate_deg:
        return np.rot90(frame, k=(rotate_deg // 90)).copy()
    return frame

def _flip_rgb(frame: np.ndarray, mode: str) -> np.ndarray:
    mode = str(mode).strip().lower()
    if mode in ("", "none"):
        return frame
    import cv2  # type: ignore
    if mode in ("h", "horizontal"):
        return cv2.flip(frame, 1)
    if mode in ("v", "vertical"):
        return cv2.flip(frame, 0)
    if mode in ("hv", "vh", "both"):
        return cv2.flip(frame, -1)
    raise ValueError(f"--gazebo-video-flip must be one of: none, horizontal, vertical, both. Got {mode}.")


def _resize_to_height(frame: np.ndarray, height: int) -> np.ndarray:
    if frame.shape[0] == int(height):
        return frame
    import cv2  # type: ignore

    scale = float(height) / float(frame.shape[0])
    width = max(1, int(round(frame.shape[1] * scale)))
    return cv2.resize(frame, (width, int(height)), interpolation=cv2.INTER_AREA)


def _make_side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    h = max(int(left.shape[0]), int(right.shape[0]))
    left_r = _resize_to_height(left, h)
    right_r = _resize_to_height(right, h)
    return np.concatenate([left_r, right_r], axis=1)


def _frame_is_blank_or_flat(frame: np.ndarray, *, std_threshold: float = 1.0) -> bool:
    arr = np.asarray(frame)
    if arr.size == 0:
        return True
    return float(arr.std()) <= float(std_threshold)


class ObsVideoRecorder:
    def __init__(self, mp4_path: Path, fps: int):
        self.mp4_path = mp4_path
        self.fps = int(fps)
        self._writer = None
        self.frames_written = 0
        self._mode = ""

    def open(self):
        self.mp4_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import imageio.v2 as imageio  # type: ignore

            self._writer = imageio.get_writer(
                str(self.mp4_path),
                fps=self.fps,
                codec="libx264",
                quality=8,
                macro_block_size=None,
            )
            self._mode = "imageio"
        except Exception:
            import cv2  # type: ignore

            self._mode = "opencv"
            self._writer = cv2.VideoWriter()
        return self

    def add_frame(self, frame: np.ndarray) -> None:
        if self._writer is None:
            raise RuntimeError("Video writer is not open.")
        if self._mode == "imageio":
            self._writer.append_data(frame)
            self.frames_written += 1
            return
        import cv2  # type: ignore

        if not self._writer.isOpened():
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            if not self._writer.open(str(self.mp4_path), fourcc, float(self.fps), (w, h)):
                raise RuntimeError(f"Failed to open OpenCV VideoWriter for {self.mp4_path}")
        self._writer.write(frame[:, :, ::-1])
        self.frames_written += 1

    def close(self) -> None:
        if self._writer is None:
            return
        if self._mode == "imageio":
            self._writer.close()
        else:
            self._writer.release()
        self._writer = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        self.close()


class UR5GazeboActionBridge(Node):
    def __init__(
        self,
        *,
        joint_state_topic: str,
        trajectory_topic: str,
        trajectory_command_mode: str,
        ur5_joint_names: list[str],
        gripper_joint_names: list[str],
        ee_frame: str,
        ur5_xacro_path: str | None,
        trajectory_time_sec: float,
        gripper_open: float,
        gripper_closed: float,
        gripper_threshold: float,
        gripper_max_effort: float,
        gripper_hysteresis: float,
        gripper_max_delta_per_step: float,
        workspace_x_min: float,
        workspace_x_max: float,
        workspace_y_min: float,
        workspace_y_max: float,
        workspace_z_min: float,
        workspace_z_max: float,
        gazebo_overhead_topic: str | None,
        gazebo_wrist_topic: str | None,
    ) -> None:
        super().__init__("smolvla_libero_to_ur5_gazebo")
        self._joint_state: Optional[JointState] = None
        self._joint_state_wall_ns = 0
        self._lock = threading.Lock()
        self._image_lock = threading.Lock()
        self._latest_rgb: dict[str, np.ndarray] = {}
        self._latest_rgb_time_ns: dict[str, int] = {}

        self.ur5_joint_names = list(ur5_joint_names)
        self.gripper_joint_names = list(gripper_joint_names)
        self.ee_frame = str(ee_frame)
        self.trajectory_time_sec = float(trajectory_time_sec)
        self.gripper_open = float(gripper_open)
        self.gripper_closed = float(gripper_closed)
        self.gripper_threshold = float(gripper_threshold)
        self.gripper_max_effort = float(gripper_max_effort)
        self.gripper_hysteresis = float(max(0.0, gripper_hysteresis))
        self.gripper_max_delta_per_step = float(max(0.0, gripper_max_delta_per_step))
        self.workspace_x_min = float(workspace_x_min)
        self.workspace_x_max = float(workspace_x_max)
        self.workspace_y_min = float(workspace_y_min)
        self.workspace_y_max = float(workspace_y_max)
        self.workspace_z_min = float(workspace_z_min)
        self.workspace_z_max = float(workspace_z_max)
        self._trajectory_topic = str(trajectory_topic)
        self._trajectory_command_mode = str(trajectory_command_mode).strip().lower()
        self._command_pose: Optional[Pose] = None
        self._last_q_target: Optional[np.ndarray] = None
        self._last_traj_cmd_wall_ns = 0
        self._stale_joint_state_warned = False
        self._workspace_clip_warned = False
        self._traj_action_log_once = False
        self._traj_topic_log_once = False
        self._gripper_log_once = False
        self._gripper_mode: Optional[str] = None
        self._last_gripper_target: Optional[tuple[float, ...]] = None
        self._cv_bridge = CvBridge() if CvBridge is not None else None

        self.create_subscription(JointState, joint_state_topic, self._joint_cb, 10)
        self.traj_pub = self.create_publisher(JointTrajectory, trajectory_topic, 10)
        self.debug_image_pub = self.create_publisher(Image, "/overhead_debug_image/image_raw", 10)
        self.traj_action_client = ActionClient(
            self, FollowJointTrajectory, "/joint_trajectory_controller/follow_joint_trajectory"
        )
        self.gripper_client = ActionClient(self, GripperCommand, "/robotiq_controller_LKJ/gripper_cmd")
        self.attach_link_client = (
            self.create_client(AttachLink, "/ATTACHLINK") if AttachLink is not None else None
        )
        self.detach_link_client = (
            self.create_client(DetachLink, "/DETACHLINK") if DetachLink is not None else None
        )
        self.get_entity_state_client = self.create_client(GetEntityState, "/get_entity_state")
        self.set_entity_state_client = self.create_client(SetEntityState, "/set_entity_state")
        self._attached_entity_name: str | None = None
        self._attached_entity_center_world: np.ndarray | None = None
        self._attached_local_offset: np.ndarray | None = None
        self._attached_local_rot: np.ndarray | None = None
        self._attached_gripper_hold_target: float | None = None

        if gazebo_overhead_topic:
            self.create_subscription(
                Image,
                str(gazebo_overhead_topic),
                self._make_image_cb("overhead"),
                qos_profile_sensor_data,
            )
        if gazebo_wrist_topic:
            self.create_subscription(
                Image,
                str(gazebo_wrist_topic),
                self._make_image_cb("wrist"),
                qos_profile_sensor_data,
            )

        (
            self.pin_model,
            self.pin_data,
            self.ee_frame_id,
            self.pin_joint_name_to_q_idx,
            self.pin_joint_name_to_v_idx,
        ) = self._load_pinocchio_model(ee_frame=ee_frame, ur5_xacro_path=ur5_xacro_path)
        self.pin_active_v_indices = self._resolve_active_velocity_indices()

    def _make_image_cb(self, key: str):
        def _cb(msg: Image) -> None:
            if self._cv_bridge is None:
                return
            try:
                bgr = self._cv_bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
                rgb = bgr[:, :, ::-1].copy()
            except Exception:
                return
            with self._image_lock:
                self._latest_rgb[key] = rgb
                self._latest_rgb_time_ns[key] = time.monotonic_ns()

        return _cb

    def get_latest_rgb(self, key: str) -> tuple[np.ndarray | None, int]:
        with self._image_lock:
            frame = self._latest_rgb.get(str(key))
            ts = int(self._latest_rgb_time_ns.get(str(key), 0))
            if frame is None:
                return None, ts
            return frame.copy(), ts

    def get_gripper_mode(self) -> str | None:
        return self._gripper_mode

    def get_gripper_closure_alpha(self) -> float | None:
        if self._last_gripper_target is None:
            return None
        denom = float(self.gripper_closed - self.gripper_open)
        if abs(denom) < 1e-8:
            return None
        return float(np.clip((float(self._last_gripper_target[0]) - self.gripper_open) / denom, 0.0, 1.0))

    def get_joint_state(self) -> JointState | None:
        with self._lock:
            return self._joint_state

    def get_attached_entity_center_world(self, entity_name: str) -> np.ndarray | None:
        if self._attached_entity_name != str(entity_name):
            return None
        if self._attached_entity_center_world is None:
            return None
        return self._attached_entity_center_world.copy()

    def _frame_translation_world(self, q: np.ndarray, frame_name: str) -> np.ndarray | None:
        fid = getattr(self.pin_model, "getFrameId")(str(frame_name))
        if fid >= len(self.pin_model.frames):
            return None
        pin.forwardKinematics(self.pin_model, self.pin_data, q)
        pin.updateFramePlacements(self.pin_model, self.pin_data)
        return np.asarray(self.pin_data.oMf[fid].translation, dtype=np.float64).copy()

    def _grasp_center_world(self, q: np.ndarray) -> np.ndarray | None:
        left = self._frame_translation_world(q, "robotiq_85_left_finger_tip_link")
        right = self._frame_translation_world(q, "robotiq_85_right_finger_tip_link")
        if left is None or right is None:
            return None
        return 0.5 * (left + right)

    def _snap_cube_to_grasp_pose(self, *, object_model: str, snap_center_world: np.ndarray) -> bool:
        if self.set_entity_state_client is None:
            logging.warning("Gazebo set_entity_state client is unavailable for snap-to-grasp.")
            return False
        if not self.set_entity_state_client.wait_for_service(timeout_sec=0.2):
            logging.warning("Gazebo /set_entity_state service is unavailable for snap-to-grasp.")
            return False
        center = np.asarray(snap_center_world, dtype=np.float64).reshape(3)
        req = SetEntityState.Request()
        req.state = EntityState()
        req.state.name = str(object_model)
        req.state.reference_frame = "world"
        req.state.pose.position.x = float(center[0])
        req.state.pose.position.y = float(center[1])
        req.state.pose.position.z = float(max(center[2], GAZEBO_CUBE_CENTER_Z))
        req.state.pose.orientation.w = 1.0
        future = self.set_entity_state_client.call_async(req)
        t0 = time.time()
        while (time.time() - t0) <= 0.5:
            if future.done():
                try:
                    result = future.result()
                except Exception:
                    logging.exception("Gazebo set_entity_state exception while snapping %s to grasp pose.", object_model)
                    return False
                success = bool(getattr(result, "success", False))
                if not success:
                    logging.warning(
                        "Gazebo set_entity_state failed while snapping %s to grasp pose | message=%s",
                        object_model,
                        getattr(result, "status_message", ""),
                    )
                return success
            time.sleep(0.005)
        logging.warning("Gazebo set_entity_state timed out while snapping %s to grasp pose.", object_model)
        return False

    def set_entity_pose_world(
        self,
        *,
        entity_name: str,
        pos_world: Sequence[float],
        quat_xyzw: Sequence[float] | None = None,
        timeout_sec: float = 0.5,
    ) -> bool:
        if self.set_entity_state_client is None:
            logging.warning("Gazebo set_entity_state client is unavailable for %s.", entity_name)
            return False
        if not self.set_entity_state_client.wait_for_service(timeout_sec=min(float(timeout_sec), 0.2)):
            logging.warning("Gazebo /set_entity_state service is unavailable for %s.", entity_name)
            return False
        pos = np.asarray(pos_world, dtype=np.float64).reshape(3)
        quat = np.asarray([0.0, 0.0, 0.0, 1.0] if quat_xyzw is None else quat_xyzw, dtype=np.float64).reshape(4)
        req = SetEntityState.Request()
        req.state = EntityState()
        req.state.name = str(entity_name)
        req.state.reference_frame = "world"
        req.state.pose.position.x = float(pos[0])
        req.state.pose.position.y = float(pos[1])
        req.state.pose.position.z = float(pos[2])
        req.state.pose.orientation.x = float(quat[0])
        req.state.pose.orientation.y = float(quat[1])
        req.state.pose.orientation.z = float(quat[2])
        req.state.pose.orientation.w = float(quat[3])
        req.state.twist.linear.x = 0.0
        req.state.twist.linear.y = 0.0
        req.state.twist.linear.z = 0.0
        req.state.twist.angular.x = 0.0
        req.state.twist.angular.y = 0.0
        req.state.twist.angular.z = 0.0
        future = self.set_entity_state_client.call_async(req)
        t0 = time.time()
        while (time.time() - t0) <= float(timeout_sec):
            if future.done():
                try:
                    result = future.result()
                except Exception:
                    logging.exception("Gazebo set_entity_state exception while setting %s", entity_name)
                    return False
                success = bool(getattr(result, "success", False))
                if not success:
                    logging.warning(
                        "Gazebo set_entity_state failed for %s | message=%s",
                        entity_name,
                        getattr(result, "status_message", ""),
                    )
                return success
            time.sleep(0.005)
        logging.warning("Gazebo set_entity_state timed out for %s.", entity_name)
        return False

    def _attach_links(self, *, robot_model: str, robot_link: str, object_model: str, object_link: str) -> bool:
        if self.attach_link_client is None:
            logging.warning("Gazebo link attach skipped because attach service client is unavailable.")
            return False
        if not self.attach_link_client.wait_for_service(timeout_sec=1.0):
            logging.warning("Gazebo link attach service /ATTACHLINK is unavailable.")
            return False
        req = AttachLink.Request()
        req.model1_name = str(robot_model)
        req.link1_name = str(robot_link)
        req.model2_name = str(object_model)
        req.link2_name = str(object_link)
        future = self.attach_link_client.call_async(req)
        t0 = time.time()
        while (time.time() - t0) <= 2.0:
            if future.done():
                try:
                    result = future.result()
                except Exception:
                    logging.exception(
                        "Gazebo link attach exception for %s::%s -> %s::%s",
                        robot_model,
                        robot_link,
                        object_model,
                        object_link,
                    )
                    return False
                success = bool(getattr(result, "success", False))
                if not success:
                    logging.warning(
                        "Gazebo link attach failed for %s::%s -> %s::%s | message=%s",
                        robot_model,
                        robot_link,
                        object_model,
                        object_link,
                        getattr(result, "message", ""),
                    )
                return success
            time.sleep(0.005)
        logging.warning(
            "Gazebo link attach timed out for %s::%s -> %s::%s",
            robot_model,
            robot_link,
            object_model,
            object_link,
        )
        return False

    def _detach_links(self, *, robot_model: str, robot_link: str, object_model: str, object_link: str) -> bool:
        if self.detach_link_client is None:
            logging.warning("Gazebo link detach skipped because detach service client is unavailable.")
            return False
        if not self.detach_link_client.wait_for_service(timeout_sec=1.0):
            logging.warning("Gazebo link detach service /DETACHLINK is unavailable.")
            return False
        req = DetachLink.Request()
        req.model1_name = str(robot_model)
        req.link1_name = str(robot_link)
        req.model2_name = str(object_model)
        req.link2_name = str(object_link)
        future = self.detach_link_client.call_async(req)
        t0 = time.time()
        while (time.time() - t0) <= 2.0:
            if future.done():
                try:
                    result = future.result()
                except Exception:
                    logging.exception(
                        "Gazebo link detach exception for %s::%s -> %s::%s",
                        robot_model,
                        robot_link,
                        object_model,
                        object_link,
                    )
                    return False
                success = bool(getattr(result, "success", False))
                if not success:
                    logging.warning(
                        "Gazebo link detach failed for %s::%s -> %s::%s | message=%s",
                        robot_model,
                        robot_link,
                        object_model,
                        object_link,
                        getattr(result, "message", ""),
                    )
                return success
            time.sleep(0.005)
        logging.warning(
            "Gazebo link detach timed out for %s::%s -> %s::%s",
            robot_model,
            robot_link,
            object_model,
            object_link,
        )
        return False

    def get_entity_state_world(self, entity_name: str, *, timeout_sec: float = 0.25) -> tuple[np.ndarray, np.ndarray] | None:
        if self.get_entity_state_client is None:
            return None
        if not self.get_entity_state_client.wait_for_service(timeout_sec=min(timeout_sec, 0.1)):
            return None
        req = GetEntityState.Request()
        req.name = str(entity_name)
        req.reference_frame = "world"
        future = self.get_entity_state_client.call_async(req)
        t0 = time.time()
        while (time.time() - t0) <= float(timeout_sec):
            if future.done():
                try:
                    result = future.result()
                except Exception:
                    logging.exception("Gazebo get_entity_state exception for %s", entity_name)
                    return None
                if not bool(getattr(result, "success", False)):
                    return None
                pose = result.state.pose
                pos = np.array(
                    [float(pose.position.x), float(pose.position.y), float(pose.position.z)],
                    dtype=np.float64,
                )
                quat = np.array(
                    [
                        float(pose.orientation.x),
                        float(pose.orientation.y),
                        float(pose.orientation.z),
                        float(pose.orientation.w),
                    ],
                    dtype=np.float64,
                )
                return pos, quat
            time.sleep(0.002)
        return None

    def update_grasp_assist(
        self,
        *,
        enabled: bool,
        source_entity_name: str | None,
        source_xy: list[float] | None,
        attach_dist_tol_m: float,
    ) -> GraspAssistDebug:
        if (not enabled) or (not source_entity_name) or (source_xy is None):
            if not enabled:
                if self._attached_entity_name is not None:
                    self._detach_links(
                        robot_model="ur5",
                        robot_link=GAZEBO_ATTACH_LINK,
                        object_model=str(self._attached_entity_name),
                        object_link="link",
                    )
                self._attached_entity_name = None
                self._attached_entity_center_world = None
                self._attached_local_offset = None
                self._attached_local_rot = None
                self._attached_gripper_hold_target = None
            return GraspAssistDebug(False, source_entity_name, self._attached_entity_name, "disabled", None, None, None)
        js = self.get_joint_state()
        if js is None:
            return GraspAssistDebug(True, source_entity_name, self._attached_entity_name, "no_joint_state", None, None, None)
        q = self.extract_q(js)
        ee_pose = self.current_pose(q)
        fingertip_midpoint = self._grasp_center_world(q)
        attach_origin = self._frame_translation_world(q, GAZEBO_ATTACH_LINK)
        # Use the actual finger pocket for grasp detection and snap placement.
        # `EE_robotiq_2f85` is only the link-attacher anchor; it is not the
        # physical center between the fingertips.
        grasp_center = fingertip_midpoint if fingertip_midpoint is not None else attach_origin
        if grasp_center is None:
            return GraspAssistDebug(True, source_entity_name, self._attached_entity_name, "no_grasp_center", None, None, None)
        candidate_pose_world = self.get_entity_state_world(str(source_entity_name))
        if candidate_pose_world is not None:
            candidate_world = np.asarray(candidate_pose_world[0], dtype=np.float64).reshape(3)
        else:
            candidate_xy_world = _libero_xy_to_gazebo_world(source_xy)
            candidate_world = np.array([candidate_xy_world[0], candidate_xy_world[1], GAZEBO_CUBE_CENTER_Z], dtype=np.float64)
        dist = float(np.linalg.norm(candidate_world - grasp_center))
        xy_dist = float(np.linalg.norm(candidate_world[:2] - grasp_center[:2]))
        z_gap = float(grasp_center[2] - candidate_world[2])
        gripper_closed = (self.get_gripper_mode() == "closed")
        closure_alpha = self.get_gripper_closure_alpha()
        state = "idle"
        if self._attached_entity_name is None:
            # The Gazebo gripper still makes first contact slightly ahead of
            # the final finger pocket, so the source cube can be nudged by a
            # few centimeters before the fingers are closed enough to attach.
            # The old 25 mm XY clamp prevented attach entirely on successful
            # LIBERO seeds even after the cube pose and grasp reference were
            # corrected.
            attach_xy_tol = float(min(float(attach_dist_tol_m), 0.055))
            attach_z_min = -0.005
            attach_z_max = 0.040
            attach_closure_min = 0.45
            if (
                gripper_closed
                and (closure_alpha is not None and closure_alpha >= attach_closure_min)
                and xy_dist <= attach_xy_tol
                and attach_z_min <= z_gap <= attach_z_max
            ):
                snap_center = grasp_center.copy()
                if attach_origin is not None:
                    palm_to_grasp = snap_center - attach_origin
                    palm_to_grasp_norm = float(np.linalg.norm(palm_to_grasp))
                    if palm_to_grasp_norm > 1e-8:
                        snap_center = snap_center - (
                            (GAZEBO_ATTACH_SNAP_PALM_OFFSET_M / palm_to_grasp_norm) * palm_to_grasp
                        )
                if not self._snap_cube_to_grasp_pose(
                    object_model=str(source_entity_name),
                    snap_center_world=snap_center,
                ):
                    state = "snap_service_failed"
                    return GraspAssistDebug(
                        True,
                        source_entity_name,
                        self._attached_entity_name,
                        state,
                        grasp_center.tolist(),
                        candidate_world.tolist(),
                        dist,
                    )
                time.sleep(0.02)
                if self._attach_links(
                    robot_model="ur5",
                    robot_link=GAZEBO_ATTACH_LINK,
                    object_model=str(source_entity_name),
                    object_link="link",
                ):
                    self._attached_entity_name = str(source_entity_name)
                    self._attached_local_offset = ee_pose.rot.T @ (snap_center - ee_pose.pos)
                    self._attached_local_rot = ee_pose.rot.T @ np.eye(3, dtype=np.float64)
                    self._attached_entity_center_world = snap_center.copy()
                    self._attached_gripper_hold_target = (
                        float(self._last_gripper_target[0]) if self._last_gripper_target is not None else None
                    )
                    state = "attached"
                    logging.info(
                        "Gazebo link attach attached %s | dist=%.4f m xy=%.4f m z_gap=%.4f m closure=%.3f grasp_center=%s cube=%s snap_center=%s hold_target=%.5f",
                        self._attached_entity_name,
                        dist,
                        xy_dist,
                        z_gap,
                        float(closure_alpha),
                        {
                            "attach_origin": attach_origin.tolist() if attach_origin is not None else None,
                            "fingertip_midpoint": fingertip_midpoint.tolist() if fingertip_midpoint is not None else None,
                            "grasp_reference": grasp_center.tolist(),
                        },
                        candidate_world.tolist(),
                        snap_center.tolist(),
                        float(self._attached_gripper_hold_target) if self._attached_gripper_hold_target is not None else float("nan"),
                    )
                else:
                    state = "attach_service_failed"
            else:
                state = "searching"
        else:
            if not gripper_closed:
                if self._detach_links(
                    robot_model="ur5",
                    robot_link=GAZEBO_ATTACH_LINK,
                    object_model=str(self._attached_entity_name),
                    object_link="link",
                ):
                    logging.info("Gazebo link attach released %s", self._attached_entity_name)
                    self._attached_entity_name = None
                    self._attached_entity_center_world = None
                    self._attached_local_offset = None
                    self._attached_local_rot = None
                    self._attached_gripper_hold_target = None
                    state = "released"
                else:
                    state = "detach_service_failed"
            elif self._attached_local_offset is not None:
                attached_center = ee_pose.pos + (ee_pose.rot @ self._attached_local_offset)
                self._attached_entity_center_world = attached_center.copy()
                if self.attach_link_client is not None:
                    state = "carrying"
                else:
                    state = "attach_service_failed"

        return GraspAssistDebug(
            enabled=True,
            source_entity_name=str(source_entity_name),
            attached_entity_name=self._attached_entity_name,
            state=state,
            grasp_center_world_m=grasp_center.tolist(),
            candidate_cube_world_m=candidate_world.tolist(),
            distance_to_cube_m=dist,
        )

    def wait_for_latest_rgb(
        self,
        key: str,
        *,
        timeout_sec: float,
        fresh_after_ns: int | None = None,
        allow_stale: bool = True,
    ) -> tuple[np.ndarray | None, int]:
        t0 = time.time()
        stale_frame: np.ndarray | None = None
        stale_ts = 0
        while True:
            frame, ts = self.get_latest_rgb(key)
            if frame is not None:
                stale_frame = frame
                stale_ts = int(ts)
                if fresh_after_ns is None or int(ts) > int(fresh_after_ns):
                    return frame, int(ts)
            if (time.time() - t0) > float(timeout_sec):
                if allow_stale:
                    return stale_frame, stale_ts
                return None, 0
            time.sleep(0.01)

    def _joint_cb(self, msg: JointState) -> None:
        with self._lock:
            self._joint_state = msg
            self._joint_state_wall_ns = time.monotonic_ns()

    def _clip_target_pose(self, pose: Pose) -> Pose:
        clipped = np.asarray(
            [
                np.clip(pose.pos[0], self.workspace_x_min, self.workspace_x_max),
                np.clip(pose.pos[1], self.workspace_y_min, self.workspace_y_max),
                np.clip(pose.pos[2], self.workspace_z_min, self.workspace_z_max),
            ],
            dtype=np.float64,
        )
        if (not self._workspace_clip_warned) and (not np.allclose(clipped, pose.pos)):
            logging.warning(
                "Clipping UR5 target pose to workspace bounds "
                f"x[{self.workspace_x_min:.3f},{self.workspace_x_max:.3f}] "
                f"y[{self.workspace_y_min:.3f},{self.workspace_y_max:.3f}] "
                f"z[{self.workspace_z_min:.3f},{self.workspace_z_max:.3f}] "
                f"raw={pose.pos.tolist()} clipped={clipped.tolist()}"
            )
            self._workspace_clip_warned = True
        return Pose(pos=clipped, rot=pose.rot.copy())

    def wait_for_joint_state(
        self,
        timeout_sec: float,
        *,
        fresh_after_ns: int | None = None,
        allow_stale: bool = True,
    ) -> JointState:
        t0 = time.time()
        stale_js: Optional[JointState] = None
        while True:
            with self._lock:
                js = self._joint_state
                js_wall_ns = int(self._joint_state_wall_ns)
            if js is not None:
                stale_js = js
                if fresh_after_ns is None or js_wall_ns > int(fresh_after_ns):
                    return js
            if (time.time() - t0) > timeout_sec:
                if stale_js is not None and allow_stale:
                    if not self._stale_joint_state_warned:
                        logging.warning(
                            "Timed out waiting for a fresh /joint_states sample; using latest available sample."
                        )
                        self._stale_joint_state_warned = True
                    return stale_js
                raise TimeoutError(f"Timed out waiting for joint state after {timeout_sec:.1f}s")
            time.sleep(0.01)

    def last_trajectory_command_time_ns(self) -> int:
        return int(self._last_traj_cmd_wall_ns)

    def wait_for_trajectory_interface(self, timeout_sec: float) -> str:
        mode = self._trajectory_command_mode
        t0 = time.time()
        last_subs = -1
        while (time.time() - t0) <= float(timeout_sec):
            action_ready = self.traj_action_client.wait_for_server(timeout_sec=0.05)
            topic_subs = int(self.traj_pub.get_subscription_count())
            if topic_subs != last_subs:
                last_subs = topic_subs
                logging.info(
                    f"Trajectory readiness probe: mode={mode} action_ready={action_ready} "
                    f"topic_subscribers={topic_subs}"
                )
            if mode == "action":
                if action_ready:
                    return "action"
            elif mode == "topic":
                if topic_subs > 0:
                    return "topic"
            else:
                if action_ready:
                    return "action"
                if topic_subs > 0:
                    return "topic"
            time.sleep(0.01)
        raise TimeoutError(
            "Timed out waiting for trajectory interface readiness. "
            "Check `ros2 control list_controllers` and ensure joint_trajectory_controller is active."
        )

    def _load_pinocchio_model(self, *, ee_frame: str, ur5_xacro_path: str | None):
        global pin
        if pin is None:
            detail = f" ({_PIN_IMPORT_ERROR})" if "_PIN_IMPORT_ERROR" in globals() else ""
            raise RuntimeError(f"pinocchio is required for IK but could not be imported{detail}")

        xacro_path = self._resolve_ur5_xacro_path(ur5_xacro_path)
        if not os.path.isfile(xacro_path):
            raise FileNotFoundError(f"UR5 xacro not found: {xacro_path}")

        urdf_out = "/tmp/ur5_smolvla_libero_to_ur5_gazebo.urdf"
        xacro_mappings = {
            "bringup": "false",
            "EE": "true",
            "EE_name": "robotiq_2f85",
        }
        xacro_env = os.environ.copy()

        def _merge_prefixes(existing_value: str, candidates: list[str]) -> str:
            merged: list[str] = []
            seen: set[str] = set()
            for prefix in [*existing_value.split(os.pathsep), *candidates]:
                if not prefix:
                    continue
                if prefix in seen:
                    continue
                if not (Path(prefix) / "share" / "ament_index").is_dir():
                    continue
                seen.add(prefix)
                merged.append(prefix)
            return os.pathsep.join(merged)

        # Preserve the currently sourced ROS environment first. This avoids
        # stale root-level overlays like /workspace/install overriding the
        # active ros2_ws install tree during xacro package resolution.
        candidate_prefixes = [
            str(Path.cwd() / "ros2_ws/install"),
            "/workspace/ros2_ws/install",
            str(Path.cwd() / "install"),
            "/workspace/install",
            "/root/dev_ws/install",
        ]
        xacro_env["AMENT_PREFIX_PATH"] = _merge_prefixes(
            xacro_env.get("AMENT_PREFIX_PATH", ""),
            candidate_prefixes,
        )
        xacro_env["CMAKE_PREFIX_PATH"] = _merge_prefixes(
            xacro_env.get("CMAKE_PREFIX_PATH", ""),
            candidate_prefixes,
        )
        xacro_python_paths: list[str] = []
        for prefix in xacro_env["AMENT_PREFIX_PATH"].split(os.pathsep):
            prefix = prefix.strip()
            if not prefix:
                continue
            for site_dir in _candidate_python_site_dirs(prefix):
                if os.path.isdir(site_dir) and site_dir not in xacro_python_paths:
                    xacro_python_paths.append(site_dir)
        existing_pythonpath = xacro_env.get("PYTHONPATH", "")
        merged_pythonpath = [p for p in xacro_python_paths if p]
        if existing_pythonpath:
            merged_pythonpath.extend([p for p in existing_pythonpath.split(os.pathsep) if p])
        if merged_pythonpath:
            xacro_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(merged_pythonpath))

        # Prefer the module path. The ROS install in this container ships an
        # easy-install xacro wrapper bound to /usr/bin/python3, which fails
        # even when the sourced runtime can import xacro normally.
        try:
            import xacro as xacro_module  # type: ignore

            doc = xacro_module.process_file(xacro_path, mappings=xacro_mappings)
            urdf_xml = re.sub(r"<!--.*?-->", "", doc.toxml(), flags=re.DOTALL)
            Path(urdf_out).write_text(urdf_xml, encoding="utf-8")
        except Exception:
            cmd = [sys.executable, "-m", "xacro", xacro_path, "bringup:=false", "EE:=true", "EE_name:=robotiq_2f85"]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, check=True, env=xacro_env)
                Path(urdf_out).write_text(res.stdout, encoding="utf-8")
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"xacro failed: {exc.stderr}") from exc

        model = pin.buildModelFromUrdf(urdf_out)
        data = model.createData()
        frame_id = model.getFrameId(ee_frame)
        if frame_id >= len(model.frames):
            raise RuntimeError(f"Frame '{ee_frame}' not found in URDF")

        name_to_q_idx = {model.names[jid]: model.joints[jid].idx_q for jid in range(1, model.njoints)}
        name_to_v_idx = {model.names[jid]: model.joints[jid].idx_v for jid in range(1, model.njoints)}
        return model, data, frame_id, name_to_q_idx, name_to_v_idx

    @staticmethod
    def _resolve_ur5_xacro_path(ur5_xacro_path: str | None) -> str:
        if ur5_xacro_path:
            return str(Path(ur5_xacro_path).expanduser())
        rel = Path("urdf/ur5_robotiq_2f85_with_cams.urdf.xacro")
        candidates: list[Path] = []
        try:
            pkg_dir = Path(get_package_share_directory("ros2srrc_ur5_gazebo"))
            candidates.append(pkg_dir / rel)
        except Exception:
            pass
        candidates.extend(
            [
                Path("/workspace/ros2_ws/src/ros2srrc_ur5_gazebo") / rel,
                Path("/workspace/src/ur5sim/ros2srrc_ur5_gazebo") / rel,
                Path("/root/dev_ws/src/ur5sim/ros2srrc_ur5_gazebo") / rel,
                Path("/workspace/ros2_ws/install/share/ros2srrc_ur5_gazebo") / rel,
                Path("/workspace/install/share/ros2srrc_ur5_gazebo") / rel,
                Path.cwd() / "ros2_ws/src/ros2srrc_ur5_gazebo" / rel,
                Path.cwd() / "src/ur5sim/ros2srrc_ur5_gazebo" / rel,
            ]
        )
        for cand in candidates:
            if cand.is_file():
                return str(cand)
        checked = "\n".join(f"  - {c}" for c in candidates)
        raise FileNotFoundError(
            "Could not resolve UR5 xacro path. Pass --ur5-xacro-path explicitly or source the ROS workspace.\n"
            f"Checked paths:\n{checked}"
        )

    def _resolve_active_velocity_indices(self) -> list[int]:
        idxs: list[int] = []
        for name in self.ur5_joint_names:
            if name not in self.pin_joint_name_to_v_idx:
                raise RuntimeError(f"Joint '{name}' missing in Pinocchio model")
            idxs.append(int(self.pin_joint_name_to_v_idx[name]))
        return idxs

    def extract_q(self, joint_state: JointState) -> np.ndarray:
        name_to_pos = {name: pos for name, pos in zip(joint_state.name, joint_state.position)}
        q = pin.neutral(self.pin_model)
        for name in self.ur5_joint_names:
            if name not in name_to_pos:
                raise RuntimeError(f"Joint '{name}' missing in /joint_states")
            q[self.pin_joint_name_to_q_idx[name]] = name_to_pos[name]
        return np.array(q, dtype=np.float64)

    def extract_full_q(self, joint_state: JointState) -> np.ndarray:
        q = pin.neutral(self.pin_model)
        for name, pos in zip(joint_state.name, joint_state.position):
            idx_q = self.pin_joint_name_to_q_idx.get(str(name))
            if idx_q is None:
                continue
            q[idx_q] = float(pos)
        return np.array(q, dtype=np.float64)

    def current_pose(self, q: np.ndarray) -> Pose:
        pin.forwardKinematics(self.pin_model, self.pin_data, q)
        pin.updateFramePlacements(self.pin_model, self.pin_data)
        cur = self.pin_data.oMf[self.ee_frame_id]
        return Pose(pos=np.array(cur.translation, dtype=np.float64), rot=np.array(cur.rotation, dtype=np.float64))

    def pose_from_joint_values(self, joint_values: list[float]) -> Pose:
        if len(joint_values) != len(self.ur5_joint_names):
            raise ValueError(f"Expected {len(self.ur5_joint_names)} joint values, got {len(joint_values)}")
        q = pin.neutral(self.pin_model)
        for name, value in zip(self.ur5_joint_names, joint_values):
            q[self.pin_joint_name_to_q_idx[name]] = float(value)
        return self.current_pose(np.asarray(q, dtype=np.float64))

    def get_latest_pose(self, *, timeout_sec: float | None = None, fresh_after_ns: int | None = None) -> Optional[Pose]:
        js: Optional[JointState]
        if timeout_sec is None:
            with self._lock:
                js = self._joint_state
        else:
            try:
                js = self.wait_for_joint_state(timeout_sec=float(timeout_sec), fresh_after_ns=fresh_after_ns, allow_stale=True)
            except TimeoutError:
                with self._lock:
                    js = self._joint_state
        if js is None:
            return None
        q = self.extract_q(js)
        return self.current_pose(q)

    def publish_debug_rgb(self, frame_rgb: np.ndarray, *, frame_id: str = "overhead_debug_image") -> None:
        if self._cv_bridge is None:
            return
        try:
            msg = self._cv_bridge.cv2_to_imgmsg(frame_rgb[:, :, ::-1], encoding="bgr8")
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = str(frame_id)
            self.debug_image_pub.publish(msg)
        except Exception:
            return

    def wait_for_pose_close(
        self,
        *,
        target: Pose,
        timeout_sec: float,
        pos_tol_m: float,
        rot_tol_rad: float,
        fresh_after_ns: int | None = None,
    ) -> tuple[bool, Pose | None]:
        t0 = time.time()
        latest_pose: Pose | None = None
        while (time.time() - t0) <= float(timeout_sec):
            latest_pose = self.get_latest_pose(timeout_sec=0.2, fresh_after_ns=fresh_after_ns)
            if latest_pose is not None:
                pos_err, rot_err = _pose_error(target, latest_pose)
                if pos_err <= float(pos_tol_m) and rot_err <= float(rot_tol_rad):
                    return True, latest_pose
            time.sleep(0.01)
        return False, latest_pose

    def set_command_pose(self, pose: Pose) -> None:
        self._command_pose = Pose(pos=np.asarray(pose.pos, dtype=np.float64), rot=np.asarray(pose.rot, dtype=np.float64))

    def get_command_pose(self) -> Optional[Pose]:
        if self._command_pose is None:
            return None
        return Pose(pos=self._command_pose.pos.copy(), rot=self._command_pose.rot.copy())

    def solve_ik(
        self,
        *,
        q_seed: np.ndarray,
        target: Pose,
        damping: float,
        max_iters: int,
        tol: float,
        orientation_weight: float,
    ) -> Optional[np.ndarray]:
        target_se3 = pin.SE3(target.rot, target.pos)
        q_sol = q_seed.copy()
        q_lo = np.asarray(self.pin_model.lowerPositionLimit, dtype=np.float64).copy()
        q_hi = np.asarray(self.pin_model.upperPositionLimit, dtype=np.float64).copy()
        finite_mask = np.isfinite(q_lo) & np.isfinite(q_hi)
        ori_w = float(np.clip(orientation_weight, 0.0, 1.0))
        for _ in range(int(max_iters)):
            pin.forwardKinematics(self.pin_model, self.pin_data, q_sol)
            pin.updateFramePlacements(self.pin_model, self.pin_data)
            current = self.pin_data.oMf[self.ee_frame_id]
            err = pin.log6(current.inverse() * target_se3).vector
            err_w = err.copy()
            err_w[3:] *= ori_w
            if np.linalg.norm(err_w) < float(tol):
                return q_sol
            jac = pin.computeFrameJacobian(
                self.pin_model, self.pin_data, q_sol, self.ee_frame_id, pin.ReferenceFrame.LOCAL
            )
            jac_w = jac.copy()
            jac_w[3:, :] *= ori_w
            jac_active = jac_w[:, self.pin_active_v_indices]
            jj_t = jac_active @ jac_active.T + (float(damping) ** 2) * np.eye(6)
            dq_active = jac_active.T @ np.linalg.solve(jj_t, err_w)
            dq = np.zeros(self.pin_model.nv, dtype=np.float64)
            dq[np.asarray(self.pin_active_v_indices, dtype=np.int64)] = dq_active
            q_sol = pin.integrate(self.pin_model, q_sol, dq)
            if np.any(finite_mask):
                q_sol[finite_mask] = np.clip(q_sol[finite_mask], q_lo[finite_mask], q_hi[finite_mask])
        return None

    def publish_trajectory(self, q_target: np.ndarray) -> None:
        msg = JointTrajectory()
        msg.joint_names = list(self.ur5_joint_names)
        positions = [float(q_target[self.pin_joint_name_to_q_idx[name]]) for name in self.ur5_joint_names]
        point = JointTrajectoryPoint()
        point.positions = positions
        secs = max(0.0, float(self.trajectory_time_sec))
        point.time_from_start.sec = int(secs)
        point.time_from_start.nanosec = int((secs - int(secs)) * 1e9)
        msg.points.append(point)
        mode = self._trajectory_command_mode
        try_action = mode in {"action", "auto"}
        try_topic = mode in {"topic", "auto"}
        subs = self.traj_pub.get_subscription_count()
        if try_action and self.traj_action_client.wait_for_server(timeout_sec=0.05):
            if not self._traj_action_log_once:
                logging.info("Trajectory command path: /joint_trajectory_controller/follow_joint_trajectory (action)")
                self._traj_action_log_once = True
            goal = FollowJointTrajectory.Goal()
            goal.trajectory = msg
            self.traj_action_client.send_goal_async(goal)
            # Mirror the same goal onto the topic interface when it exists. In
            # this Gazebo stack the action server can report ready before the
            # controller actually starts consuming goals, and that left the arm
            # stuck at the ros2_control startup pose. Topic mirroring keeps the
            # command path robust without changing the commanded trajectory.
            if subs > 0:
                if not self._traj_topic_log_once:
                    logging.info(
                        "Trajectory topic mirror active: %s (subscribers=%s)",
                        self._trajectory_topic,
                        subs,
                    )
                    self._traj_topic_log_once = True
                self.traj_pub.publish(msg)
            self._last_traj_cmd_wall_ns = time.monotonic_ns()
            return
        if try_topic and subs > 0:
            if not self._traj_topic_log_once:
                logging.info(f"Trajectory command path: {self._trajectory_topic} (topic, subscribers={subs})")
                self._traj_topic_log_once = True
            self.traj_pub.publish(msg)
            self._last_traj_cmd_wall_ns = time.monotonic_ns()
            return
        if try_topic:
            if not self._traj_topic_log_once:
                logging.warning(
                    f"No trajectory subscribers found on {self._trajectory_topic}; publishing anyway. "
                    "Check controller status with `ros2 control list_controllers`."
                )
                self._traj_topic_log_once = True
            self.traj_pub.publish(msg)
            self._last_traj_cmd_wall_ns = time.monotonic_ns()
            return
        if not self._traj_action_log_once:
            logging.warning(
                "No action server found at /joint_trajectory_controller/follow_joint_trajectory; trajectory command skipped."
            )
            self._traj_action_log_once = True

    def command_joint_values(self, joint_values: list[float], timeout_sec: float = 2.0) -> bool:
        if len(joint_values) != len(self.ur5_joint_names):
            raise ValueError(f"Expected {len(self.ur5_joint_names)} joint values, got {len(joint_values)}")
        fresh_after_ns = self.last_trajectory_command_time_ns() or None
        js = self.wait_for_joint_state(timeout_sec=timeout_sec, fresh_after_ns=fresh_after_ns, allow_stale=True)
        q_target = self.extract_q(js).copy()
        for name, value in zip(self.ur5_joint_names, joint_values):
            q_target[self.pin_joint_name_to_q_idx[name]] = float(value)
        self.publish_trajectory(q_target)
        self._last_q_target = q_target.copy()
        self.set_command_pose(self.current_pose(q_target))
        return True

    def wait_for_joint_values_close(
        self,
        *,
        target_joint_values: list[float] | np.ndarray,
        timeout_sec: float,
        tol_rad: float,
        fresh_after_ns: int | None = None,
    ) -> tuple[bool, list[float]]:
        target_joint_values = [float(v) for v in np.asarray(target_joint_values, dtype=np.float64).reshape(-1).tolist()]
        if len(target_joint_values) != len(self.ur5_joint_names):
            raise ValueError(f"Expected {len(self.ur5_joint_names)} joint values, got {len(target_joint_values)}")
        t0 = time.time()
        latest = target_joint_values
        while True:
            try:
                js = self.wait_for_joint_state(timeout_sec=0.2, fresh_after_ns=fresh_after_ns, allow_stale=True)
            except TimeoutError:
                js = None
            if js is not None:
                q = self.extract_q(js)
                latest = [float(q[self.pin_joint_name_to_q_idx[name]]) for name in self.ur5_joint_names]
                err = np.asarray(latest, dtype=np.float64) - np.asarray(target_joint_values, dtype=np.float64)
                if float(np.max(np.abs(err))) <= float(tol_rad):
                    return True, latest
            if (time.time() - t0) > float(timeout_sec):
                return False, latest
            time.sleep(0.01)

    def apply_target_joints(
        self,
        *,
        joint_values: list[float] | np.ndarray,
        gripper_action: float,
        gripper_target_override: float | None,
        send_gripper: bool,
    ) -> RosActionDebug:
        joint_values = [float(v) for v in np.asarray(joint_values, dtype=np.float64).reshape(-1).tolist()]
        if len(joint_values) != len(self.ur5_joint_names):
            raise ValueError(f"Expected {len(self.ur5_joint_names)} joint values, got {len(joint_values)}")
        fresh_after_ns = self.last_trajectory_command_time_ns() or None
        try:
            js = self.wait_for_joint_state(timeout_sec=0.5, fresh_after_ns=fresh_after_ns, allow_stale=True)
        except TimeoutError:
            js = None
        if js is None:
            return RosActionDebug(
                ik_success=False,
                delta_pos_world_m=[0.0, 0.0, 0.0],
                delta_rot_axis_angle_rad=[0.0, 0.0, 0.0],
                target_pos_world_m=[0.0, 0.0, 0.0],
                target_quat_xyzw=[0.0, 0.0, 0.0, 1.0],
                gripper_action=float(gripper_action),
                gripper_target=None,
                gripper_sent=False,
                ik_scale=1.0,
                q_current=[],
                q_target=joint_values,
            )
        q_current = self.extract_q(js)
        current_pose = self.current_pose(q_current)
        q_target = q_current.copy()
        for name, value in zip(self.ur5_joint_names, joint_values):
            q_target[self.pin_joint_name_to_q_idx[name]] = float(value)
        target_pose = self.current_pose(q_target)
        self.publish_trajectory(q_target)
        self._last_q_target = q_target.copy()
        self.set_command_pose(target_pose)

        gripper_sent = False
        gripper_target = None
        if send_gripper:
            gripper_sent, gripper_target = self.send_gripper(
                float(gripper_action),
                target_override=gripper_target_override,
            )

        return RosActionDebug(
            ik_success=True,
            delta_pos_world_m=(target_pose.pos - current_pose.pos).tolist(),
            delta_rot_axis_angle_rad=_matrix_to_axis_angle(current_pose.rot.T @ target_pose.rot).tolist(),
            target_pos_world_m=target_pose.pos.tolist(),
            target_quat_xyzw=_rot_to_quat_xyzw(target_pose.rot).tolist(),
            gripper_action=float(gripper_action),
            gripper_target=(float(gripper_target) if gripper_target is not None else None),
            gripper_sent=bool(gripper_sent),
            ik_scale=1.0,
            q_current=q_current.tolist(),
            q_target=joint_values,
        )

    def move_to_pose_with_fallback(
        self,
        *,
        target: Pose,
        damping: float,
        max_iters: int,
        tol: float,
        timeout_sec: float,
        fallback_scales: list[float],
        orientation_weight: float,
        allow_orientation_relaxation: bool,
        random_restarts: int = 0,
    ) -> tuple[bool, float, float]:
        fresh_after_ns = self.last_trajectory_command_time_ns() or None
        js = self.wait_for_joint_state(timeout_sec=timeout_sec, fresh_after_ns=fresh_after_ns, allow_stale=True)
        q_cur = self.extract_q(js)
        seed = self._last_q_target.copy() if self._last_q_target is not None else q_cur
        cur_pose = self.current_pose(q_cur)
        delta_pos = target.pos - cur_pose.pos
        delta_rot_vec = _matrix_to_axis_angle(cur_pose.rot.T @ target.rot)
        used_scale = 0.0
        weight_candidates = [float(np.clip(orientation_weight, 0.0, 1.0))]
        if bool(allow_orientation_relaxation) and weight_candidates[0] > 0.0:
            weight_candidates.append(0.0)
        seed_candidates = [seed]
        rr = int(max(0, random_restarts))
        if rr > 0:
            q_lo = np.asarray(self.pin_model.lowerPositionLimit, dtype=np.float64)
            q_hi = np.asarray(self.pin_model.upperPositionLimit, dtype=np.float64)
            finite_mask = np.isfinite(q_lo) & np.isfinite(q_hi)
            for _ in range(rr):
                q_rand = q_cur.copy()
                if np.any(finite_mask):
                    q_rand[finite_mask] = np.random.uniform(q_lo[finite_mask], q_hi[finite_mask])
                seed_candidates.append(q_rand)
        for ori_w in weight_candidates:
            for scale in fallback_scales:
                scale_f = float(scale)
                target_scaled = self._clip_target_pose(
                    Pose(
                        pos=cur_pose.pos + scale_f * delta_pos,
                        rot=cur_pose.rot @ _axis_angle_to_matrix(scale_f * delta_rot_vec),
                    )
                )
                for seed_try in seed_candidates:
                    q_next = self.solve_ik(
                        q_seed=seed_try,
                        target=target_scaled,
                        damping=damping,
                        max_iters=max_iters,
                        tol=tol,
                        orientation_weight=ori_w,
                    )
                    if q_next is None:
                        continue
                    self.publish_trajectory(q_next)
                    self._last_q_target = q_next.copy()
                    self.set_command_pose(target_scaled)
                    used_scale = scale_f
                    return True, used_scale, ori_w
        return False, used_scale, weight_candidates[-1]

    def send_gripper(self, action_value: float, *, target_override: float | None = None) -> tuple[bool, float]:
        action_clamped = float(np.clip(float(action_value), -1.0, 1.0))
        if target_override is None:
            alpha = 0.5 * (action_clamped + 1.0)
            outer_target_raw = float(self.gripper_open + alpha * (self.gripper_closed - self.gripper_open))
        else:
            outer_target_raw = float(np.clip(float(target_override), self.gripper_open, self.gripper_closed))

        # Once the cube is rigidly link-attached, Gazebo no longer gives the
        # fingers contact resistance. If we keep following the later
        # close-further targets from LIBERO, the fingers visually collapse
        # through the cube. Hold the grasp width reached at attach-time until an
        # explicit opening command asks to release.
        if self._attached_entity_name is not None and self._attached_gripper_hold_target is not None:
            outer_target_raw = float(min(outer_target_raw, self._attached_gripper_hold_target))

        if self._last_gripper_target is not None:
            prev_target = float(self._last_gripper_target[0])
            max_delta = float(max(0.0, self.gripper_max_delta_per_step))
            if max_delta > 0.0:
                outer_target = float(np.clip(outer_target_raw, prev_target - max_delta, prev_target + max_delta))
            else:
                outer_target = outer_target_raw
        else:
            outer_target = outer_target_raw

        closure_alpha = 0.0
        if abs(float(self.gripper_closed - self.gripper_open)) > 1e-8:
            closure_alpha = float(np.clip((outer_target - self.gripper_open) / (self.gripper_closed - self.gripper_open), 0.0, 1.0))
        mode = self._gripper_mode
        close_threshold = 0.45
        open_threshold = 0.35
        if mode is None:
            mode = "closed" if closure_alpha >= close_threshold else "open"
        elif mode == "open":
            if closure_alpha >= close_threshold:
                mode = "closed"
        else:
            if closure_alpha <= open_threshold:
                mode = "open"

        target_signature = (outer_target,)
        if self._last_gripper_target is not None and all(abs(a - b) < 5e-4 for a, b in zip(target_signature, self._last_gripper_target)):
            self._gripper_mode = mode
            self._last_gripper_target = target_signature
            return False, outer_target
        sent_any = False
        if self.gripper_client.wait_for_server(timeout_sec=0.1):
            goal = GripperCommand.Goal()
            goal.command.position = outer_target
            goal.command.max_effort = float(self.gripper_max_effort)
            self.gripper_client.send_goal_async(goal)
            sent_any = True
        self._gripper_mode = mode
        self._last_gripper_target = target_signature
        if sent_any and (not self._gripper_log_once):
            logging.info(
                "Gripper command path: /robotiq_controller_LKJ/gripper_cmd (action, mimic-driven adaptive gripper, continuous target), "
                f"open={self.gripper_open:.5f} closed={self.gripper_closed:.5f} "
                f"threshold={self.gripper_threshold:.5f} hysteresis={self.gripper_hysteresis:.5f} "
                f"max_effort={self.gripper_max_effort:.3f} max_delta_per_step={self.gripper_max_delta_per_step:.5f}"
            )
            self._gripper_log_once = True
        if (not sent_any) and (not self._gripper_log_once):
            logging.warning(
                "Gripper action server is not ready at /robotiq_controller_LKJ/gripper_cmd; "
                "gripper motion will be skipped until servers become available."
            )
            self._gripper_log_once = True
        return sent_any, outer_target

    def apply_action_delta(
        self,
        *,
        action: np.ndarray,
        frame_align_rot: np.ndarray,
        delta_reference: str,
        pos_scale: float,
        rot_scale: float,
        ik_damping: float,
        ik_max_iters: int,
        ik_tol: float,
        ik_fallback_scales: list[float],
        ik_orientation_weight: float,
        send_gripper: bool,
    ) -> RosActionDebug:
        fresh_after_ns = self.last_trajectory_command_time_ns() or None
        try:
            js = self.wait_for_joint_state(timeout_sec=0.5, fresh_after_ns=fresh_after_ns, allow_stale=True)
        except TimeoutError:
            js = None
        if js is None:
            return RosActionDebug(
                ik_success=False,
                delta_pos_world_m=[0.0, 0.0, 0.0],
                delta_rot_axis_angle_rad=[0.0, 0.0, 0.0],
                target_pos_world_m=[0.0, 0.0, 0.0],
                target_quat_xyzw=[0.0, 0.0, 0.0, 1.0],
                gripper_action=float(action[6]),
                gripper_target=None,
                gripper_sent=False,
                ik_scale=0.0,
                q_current=[],
                q_target=None,
            )
        q = self.extract_q(js)
        q_seed = self._last_q_target.copy() if self._last_q_target is not None else q
        cur = self.current_pose(q)
        base = self.get_command_pose() if delta_reference == "commanded" else cur
        if base is None:
            base = cur
        delta_pos = np.asarray(action[0:3], dtype=np.float64) * float(pos_scale)
        delta_rot = np.asarray(action[3:6], dtype=np.float64) * float(rot_scale)
        delta_pos = frame_align_rot @ delta_pos
        delta_rot = frame_align_rot @ delta_rot
        q_next = None
        target = Pose(pos=base.pos.copy(), rot=base.rot.copy())
        used_scale = 0.0
        for scale in ik_fallback_scales:
            scale_f = float(scale)
            target = self._clip_target_pose(
                Pose(
                    pos=base.pos + scale_f * delta_pos,
                    rot=base.rot @ _axis_angle_to_matrix(scale_f * delta_rot),
                )
            )
            q_next = self.solve_ik(
                q_seed=q_seed,
                target=target,
                damping=ik_damping,
                max_iters=ik_max_iters,
                tol=ik_tol,
                orientation_weight=ik_orientation_weight,
            )
            if q_next is not None:
                used_scale = scale_f
                break
        if q_next is not None:
            self.publish_trajectory(q_next)
            self._last_q_target = q_next.copy()
            self.set_command_pose(target)
        gripper_sent = False
        gripper_target = None
        if send_gripper:
            gripper_sent, gripper_target = self.send_gripper(float(action[6]))
        return RosActionDebug(
            ik_success=q_next is not None,
            delta_pos_world_m=(float(used_scale) * delta_pos).tolist(),
            delta_rot_axis_angle_rad=(float(used_scale) * delta_rot).tolist(),
            target_pos_world_m=target.pos.tolist(),
            target_quat_xyzw=_rot_to_quat_xyzw(target.rot).tolist(),
            gripper_action=float(action[6]),
            gripper_target=(float(gripper_target) if gripper_target is not None else None),
            gripper_sent=bool(gripper_sent),
            ik_scale=float(used_scale),
            q_current=q.tolist(),
            q_target=(q_next.tolist() if q_next is not None else None),
        )

    def apply_target_pose(
        self,
        *,
        target_pose: Pose,
        gripper_action: float,
        gripper_target_override: float | None,
        ik_damping: float,
        ik_max_iters: int,
        ik_tol: float,
        ik_orientation_weight: float,
        ik_fallback_scales: list[float],
        random_restarts: int,
        send_gripper: bool,
    ) -> RosActionDebug:
        fresh_after_ns = self.last_trajectory_command_time_ns() or None
        try:
            js = self.wait_for_joint_state(timeout_sec=0.5, fresh_after_ns=fresh_after_ns, allow_stale=True)
        except TimeoutError:
            js = None
        if js is None:
            return RosActionDebug(
                ik_success=False,
                delta_pos_world_m=[0.0, 0.0, 0.0],
                delta_rot_axis_angle_rad=[0.0, 0.0, 0.0],
                target_pos_world_m=target_pose.pos.tolist(),
                target_quat_xyzw=_rot_to_quat_xyzw(target_pose.rot).tolist(),
                gripper_action=float(gripper_action),
                gripper_target=None,
                gripper_sent=False,
                ik_scale=1.0,
                q_current=[],
                q_target=None,
            )

        q = self.extract_q(js)
        q_seed = self._last_q_target.copy() if self._last_q_target is not None else q
        cur = self.current_pose(q)
        delta_pos = target_pose.pos - cur.pos
        delta_rot = _matrix_to_axis_angle(cur.rot.T @ target_pose.rot)
        q_next = None
        clipped_target = self._clip_target_pose(target_pose)
        seed_candidates = [q_seed]
        rr = int(max(0, random_restarts))
        if rr > 0:
            q_lo = np.asarray(self.pin_model.lowerPositionLimit, dtype=np.float64)
            q_hi = np.asarray(self.pin_model.upperPositionLimit, dtype=np.float64)
            finite_mask = np.isfinite(q_lo) & np.isfinite(q_hi)
            for _ in range(rr):
                q_rand = q.copy()
                if np.any(finite_mask):
                    q_rand[finite_mask] = np.random.uniform(q_lo[finite_mask], q_hi[finite_mask])
                seed_candidates.append(q_rand)
        for scale in ik_fallback_scales:
            scale_f = float(scale)
            clipped_target = self._clip_target_pose(
                Pose(
                    pos=cur.pos + scale_f * delta_pos,
                    rot=cur.rot @ _axis_angle_to_matrix(scale_f * delta_rot),
                )
            )
            for seed_try in seed_candidates:
                q_next = self.solve_ik(
                    q_seed=seed_try,
                    target=clipped_target,
                    damping=ik_damping,
                    max_iters=ik_max_iters,
                    tol=ik_tol,
                    orientation_weight=ik_orientation_weight,
                )
                if q_next is not None:
                    break
            if q_next is not None:
                break
        if q_next is not None:
            self.publish_trajectory(q_next)
            self._last_q_target = q_next.copy()
            self.set_command_pose(clipped_target)

        gripper_sent = False
        gripper_target = None
        if send_gripper:
            gripper_sent, gripper_target = self.send_gripper(
                float(gripper_action),
                target_override=gripper_target_override,
            )

        delta_pos = clipped_target.pos - cur.pos
        delta_rot = _matrix_to_axis_angle(cur.rot.T @ clipped_target.rot)
        return RosActionDebug(
            ik_success=q_next is not None,
            delta_pos_world_m=delta_pos.tolist(),
            delta_rot_axis_angle_rad=delta_rot.tolist(),
            target_pos_world_m=clipped_target.pos.tolist(),
            target_quat_xyzw=_rot_to_quat_xyzw(clipped_target.rot).tolist(),
            gripper_action=float(gripper_action),
            gripper_target=(float(gripper_target) if gripper_target is not None else None),
            gripper_sent=bool(gripper_sent),
            ik_scale=1.0,
            q_current=q.tolist(),
            q_target=(q_next.tolist() if q_next is not None else None),
        )


def _task_strings_from_vecenv(vecenv: gym.vector.VectorEnv) -> list[str]:
    if hasattr(vecenv.envs[0], "task_description"):
        res = vecenv.call("task_description")
    elif hasattr(vecenv.envs[0], "task"):
        res = vecenv.call("task")
    else:
        res = [""] * vecenv.num_envs
    if isinstance(res, tuple):
        res = list(res)
    if not isinstance(res, list):
        res = [str(res)] * vecenv.num_envs
    return [str(x) for x in res]


def _build_frame_map(
    libero_start_pose: Pose,
    gazebo_start_pose: Pose,
    *,
    rotation_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    mode = str(rotation_mode).strip().lower()
    if mode == "identity":
        rot = np.eye(3, dtype=np.float64)
    elif mode == "start_pose":
        rot = gazebo_start_pose.rot @ libero_start_pose.rot.T
    else:
        raise ValueError(f"Unsupported frame alignment rotation mode: {rotation_mode}")
    trans = gazebo_start_pose.pos - rot @ libero_start_pose.pos
    return rot, trans


def _map_libero_pose(libero_pose: Pose, frame_rot: np.ndarray, frame_translation: np.ndarray) -> Pose:
    return Pose(pos=frame_rot @ libero_pose.pos + frame_translation, rot=frame_rot @ libero_pose.rot)


def _write_contact_sheet(path: Path, sampled_frames: list[np.ndarray]) -> None:
    if not sampled_frames:
        return
    h = max(int(f.shape[0]) for f in sampled_frames)
    frames = [_resize_to_height(f, h) for f in sampled_frames]
    sheet = np.concatenate(frames, axis=1)
    try:
        import imageio.v2 as imageio  # type: ignore

        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(path, sheet)
    except Exception as exc:
        logging.warning(f"Failed to write contact sheet at {path}: {exc}")


def _record_gazebo_frame(
    *,
    bridge: "UR5GazeboActionBridge",
    recorder: "ObsVideoRecorder | None",
    renderer: Any | None,
    source_key: str,
    rotate_deg: int,
    flip_mode: str,
    render_mode_counts: dict[str, int] | None = None,
) -> np.ndarray | None:
    if recorder is None:
        return None
    frame_raw, _ = bridge.wait_for_latest_rgb(
        source_key,
        timeout_sec=0.35,
        fresh_after_ns=None,
        allow_stale=True,
    )
    if frame_raw is not None and (not _frame_is_blank_or_flat(frame_raw)):
        frame = _rotate_rgb(frame_raw, int(rotate_deg))
        frame = _flip_rgb(frame, str(flip_mode))
        if render_mode_counts is not None:
            render_mode_counts["raw"] = int(render_mode_counts.get("raw", 0)) + 1
        recorder.add_frame(frame)
        return frame
    if renderer is not None:
        frame = renderer.render_current(timeout_sec=0.2)
        if frame is not None:
            if render_mode_counts is not None:
                render_mode_counts["state_render"] = int(render_mode_counts.get("state_render", 0)) + 1
            bridge.publish_debug_rgb(frame)
            recorder.add_frame(frame)
            return frame
    if render_mode_counts is not None:
        render_mode_counts["missing"] = int(render_mode_counts.get("missing", 0)) + 1
    return None


def _run_post_success_tail(
    *,
    args: argparse.Namespace,
    bridge: "UR5GazeboActionBridge",
    recorder_gazebo: "ObsVideoRecorder | None",
    gazebo_renderer: Any | None,
    gazebo_video_source: str,
    render_mode_counts: dict[str, int] | None,
    startup_joint_values: list[float],
    source_cube_name: str | None,
    source_cube_xy: list[float] | None,
) -> None:
    open_frames = max(0, int(args.post_success_open_frames))
    home_frames = max(0, int(args.post_success_home_frames))
    step_sec = max(0.0, float(args.post_success_step_sec))
    if open_frames <= 0 and home_frames <= 0:
        return

    logging.info(
        "Running post-success tail: open_frames=%s home_frames=%s step_sec=%.3f return_home=%s",
        open_frames,
        home_frames,
        step_sec,
        bool(args.post_success_return_home),
    )

    for _ in range(open_frames):
        if bool(args.send_gripper):
            bridge.send_gripper(-1.0, target_override=float(args.gripper_open))
        bridge.update_grasp_assist(
            enabled=bool(args.gazebo_grasp_assist),
            source_entity_name=(str(source_cube_name) if source_cube_name is not None else None),
            source_xy=source_cube_xy,
            attach_dist_tol_m=float(args.gazebo_grasp_assist_dist_tol_m),
        )
        if step_sec > 0.0:
            time.sleep(step_sec)
        _record_gazebo_frame(
            bridge=bridge,
            recorder=recorder_gazebo,
            renderer=gazebo_renderer,
            source_key=gazebo_video_source,
            rotate_deg=int(args.gazebo_video_rotate),
            flip_mode=str(args.gazebo_video_flip),
            render_mode_counts=render_mode_counts,
        )

    if bool(args.post_success_return_home):
        bridge.command_joint_values(startup_joint_values, timeout_sec=float(args.ros_ready_timeout))
        for _ in range(home_frames):
            if bool(args.send_gripper):
                bridge.send_gripper(-1.0, target_override=float(args.gripper_open))
            bridge.update_grasp_assist(
                enabled=bool(args.gazebo_grasp_assist),
                source_entity_name=(str(source_cube_name) if source_cube_name is not None else None),
                source_xy=source_cube_xy,
                attach_dist_tol_m=float(args.gazebo_grasp_assist_dist_tol_m),
            )
            if step_sec > 0.0:
                time.sleep(step_sec)
            _record_gazebo_frame(
                bridge=bridge,
                recorder=recorder_gazebo,
                renderer=gazebo_renderer,
                source_key=gazebo_video_source,
                rotate_deg=int(args.gazebo_video_rotate),
                flip_mode=str(args.gazebo_video_flip),
                render_mode_counts=render_mode_counts,
            )
        bridge.wait_for_joint_values_close(
            target_joint_values=startup_joint_values,
            timeout_sec=max(float(args.trajectory_time_sec) + 0.5, float(args.post_success_step_sec) * max(1, home_frames)),
            tol_rad=float(args.command_joint_tol_rad),
            fresh_after_ns=bridge.last_trajectory_command_time_ns() or None,
        )


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=_jsonable) + "\n")


def _resolve_export_prog_path(requested: str) -> Path:
    """Resolve the .prog output path, falling back to the repo-local path if /workspace is unavailable."""
    candidate = Path(requested).expanduser()
    if str(candidate).startswith("/workspace") and not Path("/workspace").exists():
        repo_root = Path(__file__).resolve().parents[4]
        rel = Path(str(candidate)[len("/workspace"):].lstrip("/"))
        candidate = repo_root / rel
    return candidate


def _resolve_export_policy_program_main():
    module_name = "lerobot_smolvla_bridge.export_policy_program"
    try:
        return importlib.import_module(module_name).main
    except Exception as first_exc:
        repo_root = Path(__file__).resolve().parents[4]
        candidate_roots = [
            repo_root / "ros2_ws" / "src" / "lerobot_smolvla_bridge",
            repo_root / "ros2_ws" / "install" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages",
            repo_root / "ros2_ws" / "install" / "local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "dist-packages",
            Path("/workspace/ros2_ws/src/lerobot_smolvla_bridge"),
            Path("/workspace/ros2_ws/install/lib") / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages",
            Path("/workspace/ros2_ws/install/local/lib") / f"python{sys.version_info.major}.{sys.version_info.minor}" / "dist-packages",
        ]
        for root in candidate_roots:
            root_str = str(root)
            if root.is_dir() and root_str not in sys.path:
                sys.path.insert(0, root_str)
        try:
            return importlib.import_module(module_name).main
        except Exception:
            module_path = repo_root / "ros2_ws" / "src" / "lerobot_smolvla_bridge" / "lerobot_smolvla_bridge" / "export_policy_program.py"
            if not module_path.is_file() and Path("/workspace").exists():
                module_path = Path("/workspace/ros2_ws/src/lerobot_smolvla_bridge/lerobot_smolvla_bridge/export_policy_program.py")
            if not module_path.is_file():
                raise first_exc
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            if spec is None or spec.loader is None:
                raise first_exc
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.main


def _export_actions_to_prog(
    actions_jsonl: Path,
    output_prog: Path,
    step_time: float,
) -> Path | None:
    """Invoke the export_policy_program CLI in-process to overwrite output_prog."""
    try:
        export_main = _resolve_export_policy_program_main()
    except Exception as exc:
        logging.warning("Skipping .prog export: cannot import lerobot_smolvla_bridge.export_policy_program (%s)", exc)
        return None

    if not actions_jsonl.exists():
        logging.warning("Skipping .prog export: JSONL trace missing at %s", actions_jsonl)
        return None

    output_prog.parent.mkdir(parents=True, exist_ok=True)
    try:
        if output_prog.exists():
            output_prog.unlink()
    except Exception as exc:
        logging.warning("Could not remove stale .prog before export: %s", exc)
    argv = [
        "--actions-jsonl", str(actions_jsonl),
        "--output-program", str(output_prog),
        "--step-time", f"{float(step_time):.6f}",
    ]
    try:
        rc = export_main(argv)
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 1
    except Exception as exc:
        logging.warning("Auto-export of .prog failed: %s", exc)
        return None
    if rc != 0:
        logging.warning("Auto-export of .prog returned non-zero: %s", rc)
        return None
    logging.info("Exported .prog -> %s", output_prog)
    return output_prog


def _snapshot_latest_action_trace(
    latest_actions_jsonl: Path,
    episode_dir: Path | None,
) -> tuple[Path | None, Path | None]:
    """Copy the overwritten latest action trace into the episode directory."""
    if episode_dir is None:
        return None, None
    if not latest_actions_jsonl.exists():
        return None, None

    snapshot_path = episode_dir / latest_actions_jsonl.name
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latest_actions_jsonl, snapshot_path)

    latest_meta_path = latest_actions_jsonl.with_suffix(".meta.json")
    snapshot_meta_path = snapshot_path.with_suffix(".meta.json")
    if latest_meta_path.exists():
        shutil.copy2(latest_meta_path, snapshot_meta_path)
        return snapshot_path, snapshot_meta_path
    return snapshot_path, None


def _parse_seed_list_arg(raw: str | None) -> list[int]:
    if raw is None:
        return []
    seeds: list[int] = []
    for part in str(raw).split(","):
        item = part.strip()
        if not item:
            continue
        seeds.append(int(item))
    return seeds


def _read_seed_file(path_str: str | None) -> list[int]:
    if path_str is None:
        return []
    path = Path(path_str)
    seeds: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if not item:
            continue
        seeds.append(int(item))
    return seeds


def _parse_collector_bool(val: str | bool) -> bool:
    return _parse_bool(val)


def _resolve_collector_layout_source(args: argparse.Namespace) -> str:
    explicit = str(getattr(args, "collector_layout_source", "") or "").strip().lower()
    if explicit in {"none", "seed", "real"}:
        return explicit
    return "seed" if _parse_collector_bool(args.collector_layout_rand) else "none"


def _resolve_episode_seeds(args: argparse.Namespace) -> list[int]:
    seeds: list[int] = []
    seen: set[int] = set()
    for seed in _parse_seed_list_arg(getattr(args, "seed_list", None)) + _read_seed_file(
        getattr(args, "seed_list_file", None)
    ):
        if seed in seen:
            continue
        seeds.append(seed)
        seen.add(seed)
    if not seeds:
        episode_count = max(1, int(getattr(args, "episode_count", 1)))
        if episode_count <= 1:
            seeds.append(int(args.seed))
        elif _resolve_collector_layout_source(args) == "real":
            seeds.extend([int(args.seed)] * episode_count)
        else:
            stride = max(1, int(getattr(args, "seed_stride", 1)))
            seeds.extend(int(args.seed) + (idx * stride) for idx in range(episode_count))
    return seeds


def _episode_loop_is_persistent(args: argparse.Namespace) -> bool:
    if _parse_seed_list_arg(getattr(args, "seed_list", None)):
        return False
    if _read_seed_file(getattr(args, "seed_list_file", None)):
        return False
    return int(getattr(args, "episode_count", 1)) <= 0


def _episode_seed_at_index(
    args: argparse.Namespace,
    collector_layout_source: str,
    seed_sequence: list[int],
    episode_index_zero_based: int,
) -> int:
    if episode_index_zero_based < len(seed_sequence):
        return int(seed_sequence[episode_index_zero_based])
    if collector_layout_source == "real":
        return int(args.seed)
    stride = max(1, int(getattr(args, "seed_stride", 1)))
    return int(args.seed) + (episode_index_zero_based * stride)


def _apply_collector_runner_bounds(cargs: Any, args: argparse.Namespace) -> None:
    for cli_name, collector_name in (
        ("collector_layout_bin_x_min", "layout_bin_x_min"),
        ("collector_layout_bin_x_max", "layout_bin_x_max"),
        ("collector_layout_bin_y_min", "layout_bin_y_min"),
        ("collector_layout_bin_y_max", "layout_bin_y_max"),
        ("collector_layout_cube_x_min", "layout_cube_x_min"),
        ("collector_layout_cube_x_max", "layout_cube_x_max"),
        ("collector_layout_cube_y_min", "layout_cube_y_min"),
        ("collector_layout_cube_y_max", "layout_cube_y_max"),
    ):
        value = getattr(args, cli_name, None)
        if value is not None:
            setattr(cargs, collector_name, float(value))


def _is_tri_color_suite(args: argparse.Namespace) -> bool:
    return str(getattr(args, "libero_suite", "")).strip() == "tri_color_cube_sorting"


def _make_collector_layout_helper(args: argparse.Namespace) -> Any | None:
    if _resolve_collector_layout_source(args) != "seed":
        return None
    if _is_tri_color_suite(args):
        from lerobot.scripts.lerobot_record_ur5_cube_sorting_streamlined import (
            SmolVLAUR5SortingCollector,
            build_internal_args,
            parse_args as parse_collect_args,
        )

        argv_backup = list(sys.argv)
        try:
            sys.argv = ["lerobot_record_ur5_cube_sorting_streamlined.py"]
            collect_cli = parse_collect_args()
        finally:
            sys.argv = argv_backup

        collect_cli.suite = str(args.libero_suite)
        collect_cli.layout_rand = "true"
        collect_cli.layout_randomization_mode = str(args.collector_layout_randomization_mode)
        collect_cli.layout_uniform_max_candidates = int(args.collector_layout_uniform_max_candidates)
        collect_cli.layout_curriculum_mode = str(args.collector_layout_curriculum_mode)
        collect_cli.layout_curriculum_red_bin_x = float(args.collector_layout_red_bin_x)
        collect_cli.layout_curriculum_red_bin_y = float(args.collector_layout_red_bin_y)
        collect_cli.layout_curriculum_green_bin_x = float(args.collector_layout_green_bin_x)
        collect_cli.layout_curriculum_green_bin_y = float(args.collector_layout_green_bin_y)
        collect_cli.layout_curriculum_grid_x = int(args.collector_layout_grid_x)
        collect_cli.layout_curriculum_grid_y = int(args.collector_layout_grid_y)
        collect_cli.layout_curriculum_jitter = float(args.collector_layout_jitter)
        collect_cli.layout_curriculum_phase_stride = int(args.collector_layout_phase_stride)
        collect_cli.layout_curriculum_cube_stride = int(args.collector_layout_cube_stride)
        collect_cli.layout_curriculum_phase_tries = int(args.collector_layout_phase_tries)
        collect_cli.layout_min_bin_dist = float(args.collector_layout_min_bin_dist)
        collect_cli.layout_min_cube_dist = float(args.collector_layout_min_cube_dist)
        collect_cli.layout_min_cube_bin_dist = float(args.collector_layout_min_cube_bin_dist)
        collect_cli.layout_mirror_mode = "none"
        collect_cli.balance_source_sides = "false"
        collect_cli.curriculum_split = "all"
        for cli_name in (
            "collector_layout_bin_x_min",
            "collector_layout_bin_x_max",
            "collector_layout_bin_y_min",
            "collector_layout_bin_y_max",
            "collector_layout_cube_x_min",
            "collector_layout_cube_x_max",
            "collector_layout_cube_y_min",
            "collector_layout_cube_y_max",
        ):
            value = getattr(args, cli_name, None)
            if value is not None:
                setattr(collect_cli, cli_name.replace("collector_", ""), float(value))

        collect_args = build_internal_args(collect_cli)
        return SmolVLAUR5SortingCollector(collect_args)

    from lerobot.scripts.lerobot_record_ur5_cube_sorting import UR5SortingCollector, parse_args as parse_collect_args

    argv_backup = list(sys.argv)
    try:
        sys.argv = ["lerobot_record_ur5_cube_sorting.py"]
        cargs = parse_collect_args()
    finally:
        sys.argv = argv_backup

    cargs.layout_rand = True
    cargs.layout_curriculum_mode = str(args.collector_layout_curriculum_mode)
    cargs.layout_curriculum_red_bin_x = float(args.collector_layout_red_bin_x)
    cargs.layout_curriculum_red_bin_y = float(args.collector_layout_red_bin_y)
    cargs.layout_curriculum_green_bin_x = float(args.collector_layout_green_bin_x)
    cargs.layout_curriculum_green_bin_y = float(args.collector_layout_green_bin_y)
    cargs.layout_curriculum_grid_x = int(args.collector_layout_grid_x)
    cargs.layout_curriculum_grid_y = int(args.collector_layout_grid_y)
    cargs.layout_curriculum_jitter = float(args.collector_layout_jitter)
    cargs.layout_curriculum_phase_stride = int(args.collector_layout_phase_stride)
    cargs.layout_curriculum_cube_stride = int(args.collector_layout_cube_stride)
    cargs.layout_curriculum_phase_tries = int(args.collector_layout_phase_tries)
    cargs.layout_min_bin_dist = float(args.collector_layout_min_bin_dist)
    cargs.layout_min_cube_dist = float(args.collector_layout_min_cube_dist)
    cargs.layout_min_cube_bin_dist = float(args.collector_layout_min_cube_bin_dist)
    cargs.layout_mirror_mode = "none"
    cargs.balance_source_sides = False
    _apply_collector_runner_bounds(cargs, args)
    return UR5SortingCollector(cargs)


def _extract_layout_snapshot(collector_layout_helper: Any, libero_env: Any) -> LayoutSnapshot:
    bins = collector_layout_helper._bin_positions(libero_env)
    cubes = collector_layout_helper._cube_positions(libero_env)
    meta = dict(getattr(collector_layout_helper, "_last_layout_meta", {}) or {})
    return LayoutSnapshot(
        bins_xy={str(k): [float(v[0]), float(v[1])] for k, v in bins.items()},
        cubes_xy={str(k): [float(v[0]), float(v[1])] for k, v in cubes.items()},
        layout_meta=meta,
    )


def _prepare_initial_observation(
    *,
    args: argparse.Namespace,
    env: gym.vector.VectorEnv,
    collector_layout_helper: Any | None,
    episode_seed: int,
    previous_xy: Mapping[str, np.ndarray] | None = None,
) -> tuple[Mapping[str, Any], LayoutSnapshot | None, dict[str, np.ndarray] | None]:
    obs, _ = env.reset(seed=episode_seed)

    def _with_batch_dim(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: _with_batch_dim(v) for k, v in x.items()}
        arr = np.asarray(x)
        return np.expand_dims(arr, axis=0)

    layout_snapshot = None
    next_previous_xy = None if previous_xy is None else {
        k: np.asarray(v, dtype=np.float64) for k, v in previous_xy.items()
    }
    layout_source = _resolve_collector_layout_source(args)
    if layout_source == "seed" and collector_layout_helper is not None:
        sub_envs = getattr(env, "envs", None)
        if not isinstance(sub_envs, (list, tuple)) or len(sub_envs) == 0:
            raise RuntimeError("collector-layout-rand requires direct access to vec env sub-env.")
        libero_env = sub_envs[0]
        obj_of_interest = list(libero_env._env.obj_of_interest)
        source_cube = str(obj_of_interest[0]) if len(obj_of_interest) >= 1 else None
        target_bin = str(obj_of_interest[1]) if len(obj_of_interest) >= 2 else None
        task_text_hint = str(getattr(libero_env, "task_description", "")).strip()
        reach_ref_xy = np.asarray(obs["robot_state"]["eef"]["pos"][0][:2], dtype=np.float64).copy()
        layout_seed = int(episode_seed)
        rng = np.random.default_rng(layout_seed)
        collector_layout_helper._apply_layout_randomization(
            libero_env=libero_env,
            rng=rng,
            seed_hint=layout_seed,
            source_cube=source_cube,
            target_bin=target_bin,
            preferred_source_side=None,
            reach_ref_xy=reach_ref_xy,
            task_text=task_text_hint,
        )
        layout_snapshot = _extract_layout_snapshot(collector_layout_helper, libero_env)
        layout_snapshot.layout_meta.setdefault("source_cube_name", source_cube)
        layout_snapshot.layout_meta.setdefault("target_bin_name", target_bin)
        logging.info(
            "Applied collector layout randomization in Gazebo runner | seed=%s source=%s target=%s mode=%s scenario=%s",
            layout_seed,
            source_cube,
            target_bin,
            str(getattr(collector_layout_helper.args, "layout_curriculum_mode", "none")),
            layout_snapshot.layout_meta.get("scenario_name"),
        )
    elif layout_source == "real":
        sub_envs = getattr(env, "envs", None)
        if not isinstance(sub_envs, (list, tuple)) or len(sub_envs) == 0:
            raise RuntimeError("collector-layout-source=real requires direct access to vec env sub-env.")
        libero_env = sub_envs[0]
        obj_of_interest = list(libero_env._env.obj_of_interest)
        source_cube = str(obj_of_interest[0]) if len(obj_of_interest) >= 1 else None
        target_bin = str(obj_of_interest[1]) if len(obj_of_interest) >= 2 else None
        if getattr(args, "layout_snapshot_json", None):
            layout_snapshot = _load_layout_snapshot_from_json(Path(str(args.layout_snapshot_json)))
            layout_snapshot.layout_meta.setdefault("source", "validated_layout_snapshot")
            layout_snapshot.layout_meta["layout_snapshot_json"] = str(_resolve_input_path(str(args.layout_snapshot_json)))
            logging.info("Loaded validated digital twin layout from %s", args.layout_snapshot_json)
        else:
            real_layout_obj = capture_layout_snapshot_from_camera(previous_xy=previous_xy)
            real_layout_meta = dict(real_layout_obj.get("layout_meta", {}) or {})
            real_layout_meta["source"] = "aruco_real_twin"
            layout_snapshot = LayoutSnapshot(
                bins_xy={str(k): [float(v[0]), float(v[1])] for k, v in dict(real_layout_obj.get("bins_xy", {})).items()},
                cubes_xy={str(k): [float(v[0]), float(v[1])] for k, v in dict(real_layout_obj.get("cubes_xy", {})).items()},
                layout_meta=real_layout_meta,
            )
        if source_cube is not None:
            layout_snapshot.layout_meta.setdefault("source_cube_name", source_cube)
        if target_bin is not None:
            layout_snapshot.layout_meta.setdefault("target_bin_name", target_bin)
        apply_layout_snapshot_to_libero_env(
            libero_env,
            {
                "bins_xy": layout_snapshot.bins_xy,
                "cubes_xy": layout_snapshot.cubes_xy,
                "layout_meta": layout_snapshot.layout_meta,
            },
        )
        next_previous_xy = {
            **{str(k): np.asarray(v, dtype=np.float64) for k, v in layout_snapshot.bins_xy.items()},
            **{str(k): np.asarray(v, dtype=np.float64) for k, v in layout_snapshot.cubes_xy.items()},
        }
        logging.info(
            "Applied real digital twin layout in Gazebo runner | source=%s bins=%d cubes=%d",
            layout_snapshot.layout_meta.get("source"),
            len(layout_snapshot.bins_xy),
            len(layout_snapshot.cubes_xy),
        )

    warmup_steps = max(0, int(args.collector_warmup_steps))
    if warmup_steps > 0:
        used_collector_refresh = False
        sub_envs = getattr(env, "envs", None)
        if isinstance(sub_envs, (list, tuple)) and len(sub_envs) > 0:
            sub_env = sub_envs[0]
            if hasattr(sub_env, "_env") and hasattr(sub_env, "_format_raw_obs"):
                try:
                    action_dim = int(env.single_action_space.shape[0])
                except Exception:
                    action_dim = int(env.action_space.shape[1])
                raw_action = np.zeros((action_dim,), dtype=np.float32)
                raw_action[-1] = float(args.collector_warmup_gripper_cmd)
                for _ in range(warmup_steps):
                    raw_obs, _, _, _ = sub_env._env.step(raw_action.tolist())
                    formatted = sub_env._format_raw_obs(raw_obs)
                    obs = _with_batch_dim(formatted)
                used_collector_refresh = True
        if not used_collector_refresh:
            try:
                action_dim = int(env.single_action_space.shape[0])
            except Exception:
                action_dim = int(env.action_space.shape[1])
            warmup_action = np.zeros((env.num_envs, action_dim), dtype=np.float32)
            warmup_action[:, -1] = float(args.collector_warmup_gripper_cmd)
            for _ in range(warmup_steps):
                obs, _, terminated, truncated, _ = env.step(warmup_action)
                if bool(np.any(np.asarray(terminated) | np.asarray(truncated))):
                    obs, _ = env.reset(seed=episode_seed)
                    break

    if layout_source == "seed" and collector_layout_helper is not None:
        sub_envs = getattr(env, "envs", None)
        if isinstance(sub_envs, (list, tuple)) and len(sub_envs) > 0:
            layout_snapshot = _extract_layout_snapshot(collector_layout_helper, sub_envs[0])
            if layout_snapshot is not None:
                layout_snapshot.layout_meta.setdefault("source_cube_name", source_cube)
                layout_snapshot.layout_meta.setdefault("target_bin_name", target_bin)
    return obs, layout_snapshot, next_previous_xy


def _select_layout_point(points: Mapping[str, list[float]], token: str) -> list[float]:
    token_l = str(token).lower()
    for k, v in points.items():
        if token_l in str(k).lower():
            return [float(v[0]), float(v[1])]
    if not points:
        raise ValueError(f"No layout points available for token={token}")
    first_key = sorted(points.keys())[0]
    v = points[first_key]
    return [float(v[0]), float(v[1])]


def _libero_xy_to_gazebo_world(xy: list[float]) -> tuple[float, float]:
    return (
        float(GAZEBO_LAYOUT_TRANSLATION_X + float(xy[0])),
        float(GAZEBO_LAYOUT_TRANSLATION_Y + float(xy[1])),
    )


def _model_color_from_name(name: str) -> str:
    return "green" if "green" in str(name).lower() else "red"


def _ode_surface_block(mu: float = 1.0) -> str:
    return f"""<surface>
          <friction>
            <ode>
              <mu>{mu:.6f}</mu>
              <mu2>{mu:.6f}</mu2>
              <fdir1>0 0 0</fdir1>
              <slip1>0</slip1>
              <slip2>0</slip2>
            </ode>
            <torsional>
              <coefficient>1</coefficient>
              <patch_radius>0</patch_radius>
              <surface_radius>0</surface_radius>
              <use_patch_radius>1</use_patch_radius>
              <ode><slip>0</slip></ode>
            </torsional>
          </friction>
          <bounce>
            <restitution_coefficient>0</restitution_coefficient>
            <threshold>1e+06</threshold>
          </bounce>
          <contact>
            <collide_without_contact>0</collide_without_contact>
            <collide_without_contact_bitmask>1</collide_without_contact_bitmask>
            <collide_bitmask>1</collide_bitmask>
            <ode>
              <soft_cfm>0</soft_cfm>
              <soft_erp>0.2</soft_erp>
              <kp>1e+13</kp>
              <kd>1</kd>
              <max_vel>0.01</max_vel>
              <min_depth>0</min_depth>
            </ode>
            <bullet>
              <split_impulse>1</split_impulse>
              <split_impulse_penetration_threshold>-0.01</split_impulse_penetration_threshold>
              <soft_cfm>0</soft_cfm>
              <soft_erp>0.2</soft_erp>
              <kp>1e+13</kp>
              <kd>1</kd>
            </bullet>
          </contact>
        </surface>"""


def _render_bin_model(name: str, x: float, y: float, color: str) -> str:
    rgba = "0.16 0.64 0.21 1" if color == "green" else "0.84 0.15 0.15 1"
    surface = _ode_surface_block(mu=1.0)
    return f"""
    <model name='{name}'>
      <static>1</static>
      <pose>{x:.6f} {y:.6f} {GAZEBO_BIN_BASE_Z:.6f} 0 0 0</pose>
      <link name='link'>
        <collision name='base_collision'><geometry><box><size>0.150 0.150 0.004</size></box></geometry>{surface}</collision>
        <collision name='wall_f_collision'><pose>0 0.073 0.020 0 0 0</pose><geometry><box><size>0.150 0.004 0.040</size></box></geometry>{surface}</collision>
        <collision name='wall_b_collision'><pose>0 -0.073 0.020 0 0 0</pose><geometry><box><size>0.150 0.004 0.040</size></box></geometry>{surface}</collision>
        <collision name='wall_l_collision'><pose>-0.073 0 0.020 0 0 0</pose><geometry><box><size>0.004 0.150 0.040</size></box></geometry>{surface}</collision>
        <collision name='wall_r_collision'><pose>0.073 0 0.020 0 0 0</pose><geometry><box><size>0.004 0.150 0.040</size></box></geometry>{surface}</collision>
        <visual name='base_visual'><geometry><box><size>0.150 0.150 0.004</size></box></geometry><material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual>
        <visual name='wall_f_visual'><pose>0 0.073 0.020 0 0 0</pose><geometry><box><size>0.150 0.004 0.040</size></box></geometry><material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual>
        <visual name='wall_b_visual'><pose>0 -0.073 0.020 0 0 0</pose><geometry><box><size>0.150 0.004 0.040</size></box></geometry><material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual>
        <visual name='wall_l_visual'><pose>-0.073 0 0.020 0 0 0</pose><geometry><box><size>0.004 0.150 0.040</size></box></geometry><material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual>
        <visual name='wall_r_visual'><pose>0.073 0 0.020 0 0 0</pose><geometry><box><size>0.004 0.150 0.040</size></box></geometry><material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual>
      </link>
    </model>"""


def _render_cube_model(name: str, x: float, y: float, color: str) -> str:
    rgba = "0.16 0.64 0.21 1" if color == "green" else "0.84 0.15 0.15 1"
    surface = _ode_surface_block(mu=1.0)
    return f"""
    <model name='{name}'>
      <static>0</static>
      <allow_auto_disable>false</allow_auto_disable>
      <pose>{x:.6f} {y:.6f} {GAZEBO_CUBE_CENTER_Z:.6f} 0 0 0</pose>
      <link name='link'>
        <inertial><mass>0.08</mass><inertia><ixx>0.00005</ixx><iyy>0.00005</iyy><izz>0.00005</izz></inertia></inertial>
        <collision name='collision'><max_contacts>10</max_contacts><geometry><box><size>0.057 0.057 0.057</size></box></geometry>{surface}</collision>
        <visual name='visual'><geometry><box><size>0.057 0.057 0.057</size></box></geometry><material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual>
      </link>
    </model>"""


def _render_sorting_world(layout_snapshot: LayoutSnapshot | None) -> str:
    if layout_snapshot is None:
        bins_xy = {
            "sorting_bin_red_1": [-0.20, -0.04],
            "sorting_bin_green_1": [0.00, -0.04],
        }
        cubes_xy = {
            "sorting_cube_red_1": [-0.10, 0.02],
            "sorting_cube_red_2": [-0.02, -0.02],
            "sorting_cube_green_1": [0.04, 0.08],
            "sorting_cube_green_2": [0.08, -0.08],
        }
    else:
        bins_xy = dict(layout_snapshot.bins_xy)
        cubes_xy = dict(layout_snapshot.cubes_xy)

    rendered_bins = []
    for name, xy in sorted(bins_xy.items()):
        x_world, y_world = _libero_xy_to_gazebo_world(xy)
        rendered_bins.append(_render_bin_model(name, x_world, y_world, _model_color_from_name(name)))

    rendered_cubes = []
    for name, xy in sorted(cubes_xy.items()):
        x_world, y_world = _libero_xy_to_gazebo_world(xy)
        rendered_cubes.append(_render_cube_model(name, x_world, y_world, _model_color_from_name(name)))

    return f"""<sdf version='1.7'>
  <world name='ur5_tabletop'>
    <physics name='default_physics' default='0' type='ode'>
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
      <real_time_update_rate>1000</real_time_update_rate>
    </physics>
    <gravity>0 0 -9.8</gravity>
    <scene>
      <ambient>0.7 0.7 0.7 1</ambient>
      <background>0.85 0.85 0.85 1</background>
      <shadows>true</shadows>
    </scene>
    <plugin name='gazebo_ros_state' filename='libgazebo_ros_state.so'/>
    <plugin name='gazebo_link_attacher' filename='libgazebo_link_attacher.so'/>
    <light name='sun' type='directional'>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>1 1 1 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.3 0.2 -1</direction>
    </light>
    <model name='ground_plane'>
      <static>1</static>
      <link name='link'>
        <collision name='collision'>
          <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
        </collision>
        <visual name='visual'>
          <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
          <material><script><uri>file://media/materials/scripts/gazebo.material</uri><name>Gazebo/Grey</name></script></material>
        </visual>
      </link>
    </model>
    <include>
      <uri>model://target_table</uri>
      <name>target_table</name>
      <pose>{GAZEBO_TABLE_CENTER_X:.6f} {GAZEBO_TABLE_CENTER_Y:.6f} 0 0 0 0</pose>
    </include>
{''.join(rendered_bins)}
{''.join(rendered_cubes)}
  </world>
</sdf>
"""


def _write_gazebo_world(run_dir: Path, layout_snapshot: LayoutSnapshot | None) -> Path:
    world_path = run_dir / "generated_ur5_tabletop.world"
    world_path.write_text(_render_sorting_world(layout_snapshot), encoding="utf-8")
    return world_path


def _apply_layout_snapshot_to_gazebo_scene(
    bridge: UR5GazeboActionBridge,
    layout_snapshot: LayoutSnapshot | None,
) -> None:
    if layout_snapshot is None:
        return
    bridge.update_grasp_assist(
        enabled=False,
        source_entity_name=None,
        source_xy=None,
        attach_dist_tol_m=0.0,
    )
    for name, xy in sorted(layout_snapshot.bins_xy.items()):
        world_x, world_y = _libero_xy_to_gazebo_world(xy)
        bridge.set_entity_pose_world(
            entity_name=str(name),
            pos_world=[world_x, world_y, GAZEBO_BIN_BASE_Z],
            quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        )
    for name, xy in sorted(layout_snapshot.cubes_xy.items()):
        world_x, world_y = _libero_xy_to_gazebo_world(xy)
        bridge.set_entity_pose_world(
            entity_name=str(name),
            pos_world=[world_x, world_y, GAZEBO_CUBE_CENTER_Z],
            quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        )
    time.sleep(0.10)


def _load_replay_steps(path: Path) -> list[ReplayStep]:
    rows: list[ReplayStep] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append(
                ReplayStep(
                    step=int(row["step"]),
                    target_pos_world_m=np.asarray(row["target_pos_world_m"], dtype=np.float64),
                    target_quat_xyzw=np.asarray(row["target_quat_xyzw"], dtype=np.float64),
                    target_joint_values=(
                        np.asarray(row["target_joint_values"], dtype=np.float64)
                        if row.get("target_joint_values") is not None
                        else None
                    ),
                    gripper_action=float(row.get("gripper_action", 0.0)),
                    gripper_target=(float(row["gripper_target"]) if row.get("gripper_target") is not None else None),
                    libero_next_gripper_qpos=(
                        np.asarray(row["libero_next_gripper_qpos"], dtype=np.float64)
                        if row.get("libero_next_gripper_qpos") is not None
                        else None
                    ),
                )
            )
    return rows


def _resolve_input_path(path_value: str | os.PathLike[str]) -> Path:
    raw = str(path_value)
    path = Path(raw).expanduser()
    if path.is_file():
        return path.resolve()
    if raw.startswith("/workspace/"):
        repo_root = Path(__file__).resolve().parents[4]
        candidate = repo_root / raw[len("/workspace/") :].lstrip("/")
        if candidate.is_file():
            return candidate.resolve()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _load_layout_snapshot_from_json(path: Path | str) -> LayoutSnapshot:
    path = _resolve_input_path(path)
    obj = json.loads(path.read_text(encoding="utf-8"))
    if "layout_snapshot" in obj and isinstance(obj["layout_snapshot"], Mapping):
        obj = obj["layout_snapshot"]
    bins_xy = {str(k): [float(v[0]), float(v[1])] for k, v in dict(obj["bins_xy"]).items()}
    cubes_xy = {str(k): [float(v[0]), float(v[1])] for k, v in dict(obj["cubes_xy"]).items()}
    layout_meta = dict(obj.get("layout_meta", {}) or {})
    return LayoutSnapshot(bins_xy=bins_xy, cubes_xy=cubes_xy, layout_meta=layout_meta)


def _resolve_replay_layout_snapshot(args: argparse.Namespace, replay_path: Path) -> LayoutSnapshot | None:
    candidate_paths: list[Path] = []
    if getattr(args, "replay_layout_json", None):
        candidate_paths.append(Path(args.replay_layout_json).expanduser().resolve())
    candidate_paths.append(replay_path.with_suffix(".layout.json"))
    candidate_paths.append(replay_path.parent / "run_meta.json")
    for candidate in candidate_paths:
        if candidate.is_file():
            try:
                return _load_layout_snapshot_from_json(candidate)
            except Exception as exc:
                logging.warning("Failed to load replay layout snapshot from %s: %s", candidate, exc)
    return None


def _record_run_meta(run_dir: Path, meta: dict[str, Any]) -> None:
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=_jsonable), encoding="utf-8")


def _launch_gazebo_if_needed(
    args: argparse.Namespace,
    run_dir: Path,
    *,
    world_path: Path | None = None,
) -> tuple[Optional[subprocess.Popen], Any, bool]:
    gazebo_proc = None
    gazebo_log_fh = None
    gazebo_launched_by_runner = False
    if not args.auto_launch_gazebo:
        return gazebo_proc, gazebo_log_fh, gazebo_launched_by_runner

    gui_requested = bool(_parse_bool(args.gazebo_gui)) and (not bool(_parse_bool(args.gazebo_headless)))
    if gui_requested and (not os.environ.get("DISPLAY", "").strip()):
        logging.warning(
            "Gazebo GUI is requested but DISPLAY is not set in this shell. gzserver can still run headless."
        )
    gzserver_running = _proc_running_exact("gzserver")
    gzclient_running = _proc_running_exact("gzclient")
    if gzserver_running and bool(args.restart_gazebo):
        logging.info(
            "Existing Gazebo process detected and --restart-gazebo is enabled; terminating old gzclient/gzserver before launch."
        )
        _terminate_cmdline_processes(["ros2 launch lerobot_ur5_sim ur5_tabletop.launch.py"], sig="TERM")
        _terminate_exact_processes(["gzclient"], sig="TERM")
        _wait_for_proc_state("gzclient", should_be_running=False, timeout_sec=2.0)
        _terminate_exact_processes(["gzserver"], sig="TERM")
        if not _wait_for_proc_state("gzserver", should_be_running=False, timeout_sec=6.0):
            _terminate_cmdline_processes(["ros2 launch lerobot_ur5_sim ur5_tabletop.launch.py"], sig="KILL")
            _terminate_exact_processes(["gzserver", "gzclient"], sig="KILL")
            _wait_for_proc_state("gzserver", should_be_running=False, timeout_sec=2.0)
            _wait_for_proc_state("gzclient", should_be_running=False, timeout_sec=2.0)
        gzserver_running = _proc_running_exact("gzserver")
        gzclient_running = _proc_running_exact("gzclient")
    if gzserver_running:
        if gui_requested and (bool(args.force_gzclient) or (not gzclient_running)):
            logging.info("Detected existing gzserver without a reusable GUI; gzclient launch will be deferred until the server is ready.")
        elif gui_requested:
            logging.info("Detected existing gzserver and gzclient; reusing existing Gazebo GUI.")
        else:
            logging.info("Detected existing gzserver process; skipping Gazebo auto-launch.")
        return gazebo_proc, gazebo_log_fh, gazebo_launched_by_runner

    gazebo_log = run_dir / "gazebo_launch.log"
    gazebo_log_fh = open(gazebo_log, "w", encoding="utf-8")
    world_arg = str(world_path if world_path is not None else "")
    headless = bool(_parse_bool(args.gazebo_headless))
    launch_gui = False if gui_requested else bool(_parse_bool(args.gazebo_gui))
    env_prefix = (
        "unset LIBGL_ALWAYS_SOFTWARE MESA_LOADER_DRIVER_OVERRIDE LIBGL_DRI3_DISABLE QT_QPA_FONTDIR PYTHONHOME; "
        "export QT_QPA_PLATFORM=xcb; "
        + (f'export QT_PLUGIN_PATH="{SYSTEM_QT_PLUGIN_PATH}"; ' if os.path.isdir(SYSTEM_QT_PLUGIN_PATH) else "")
        + (
            f'export QT_QPA_PLATFORM_PLUGIN_PATH="{SYSTEM_QT_PLATFORM_PLUGIN_PATH}"; '
            if os.path.isdir(SYSTEM_QT_PLATFORM_PLUGIN_PATH)
            else ""
        )
    )
    if headless:
        env_prefix = (
            "export LIBGL_ALWAYS_SOFTWARE=1; "
            "export MESA_LOADER_DRIVER_OVERRIDE=llvmpipe; "
            "export LIBGL_DRI3_DISABLE=1; "
            "export QT_QPA_PLATFORM=offscreen; "
            "export DISPLAY=; "
        )
    launch_cmd = (
        "source /opt/ros/humble/setup.bash; "
        "if [ -f /workspace/ros2_ws/install/setup.bash ]; then source /workspace/ros2_ws/install/setup.bash; fi; "
        + env_prefix
        + f"export QT_X11_NO_MITSHM=1; "
        f"ros2 launch lerobot_ur5_sim ur5_tabletop.launch.py gui:={str(launch_gui).lower()} "
        f"headless:={str(headless).lower()} "
        + (f"world:={world_arg}" if world_arg else "")
    )
    launch_env = dict(os.environ)
    launch_env["ROS_DOMAIN_ID"] = str(int(args.ros_domain_id))
    gazebo_proc = subprocess.Popen(
        ["bash", "-lc", launch_cmd],
        stdout=gazebo_log_fh,
        stderr=subprocess.STDOUT,
        env=launch_env,
    )
    gazebo_launched_by_runner = True
    logging.info(
        f"Auto-launched Gazebo (pid={gazebo_proc.pid}) with logs at {gazebo_log}; warming up for {float(args.gazebo_warmup_sec):.1f}s."
    )
    if float(args.gazebo_warmup_sec) > 0.0:
        time.sleep(float(args.gazebo_warmup_sec))
    if gui_requested:
        logging.info("Gazebo server launch completed; standalone gzclient launch is deferred until ROS interfaces are ready.")
    return gazebo_proc, gazebo_log_fh, gazebo_launched_by_runner


def _build_policy_and_env(args: argparse.Namespace, device: torch.device):
    env_cfg = make_env_config(
        "libero",
        task=args.libero_suite,
        camera_name=args.camera_name,
        control_mode=args.control_mode,
        fps=args.fps,
        episode_length=args.episode_length,
        observation_width=args.observation_width,
        observation_height=args.observation_height,
        robot=args.robot,
        init_states=_parse_bool(args.init_states),
        task_ids=[int(args.libero_task_id)],
    )
    envs = make_env(env_cfg, n_envs=args.n_envs, use_async_envs=False, trust_remote_code=False)
    if args.libero_suite not in envs:
        raise KeyError(f"Suite '{args.libero_suite}' not found. Available: {list(envs.keys())}")
    if args.libero_task_id not in envs[args.libero_suite]:
        raise KeyError(f"Task id {args.libero_task_id} not found. Available: {list(envs[args.libero_suite].keys())}")
    env = envs[args.libero_suite][args.libero_task_id]
    canonical_tasks = _task_strings_from_vecenv(env)
    task_used = [str(args.prompt)] * env.num_envs if args.prompt is not None else canonical_tasks

    model_dir = resolve_model_dir(args.policy_path)
    repo_cfg = _load_repo_config_json(model_dir)
    policy_cfg_obj = make_policy_config(policy_type="smolvla", pretrained_path=model_dir, device=str(device))
    policy_cfg = getattr(policy_cfg_obj, "policy", policy_cfg_obj)
    policy_cfg = _patch_cfg_from_repo_json(policy_cfg, repo_cfg)
    if hasattr(policy_cfg, "pretrained_path"):
        _safe_setattr(policy_cfg, "pretrained_path", model_dir)
    if hasattr(policy_cfg, "path"):
        _safe_setattr(policy_cfg, "path", model_dir)
    if hasattr(policy_cfg, "device"):
        _safe_setattr(policy_cfg, "device", str(device))
    policy_cfg = _coerce_feature_maps(policy_cfg)
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map={})
    policy.eval()

    proc_cfg = _coerce_feature_maps(getattr(policy, "config", policy_cfg))
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=proc_cfg,
        pretrained_path=model_dir,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=proc_cfg)
    return envs, env, task_used, model_dir, repo_cfg, env_cfg, policy_cfg, policy, preprocessor, postprocessor, env_preprocessor, env_postprocessor


def run_policy_rollout(
    *,
    args: argparse.Namespace,
    env: gym.vector.VectorEnv,
    policy: Any,
    env_preprocessor: Any,
    env_postprocessor: Any,
    preprocessor: Any,
    postprocessor: Any,
    bridge: UR5GazeboActionBridge,
    task_used: list[str],
    use_amp: bool,
    device: torch.device,
    run_dir: Path,
    action_trace_path: Path,
    initial_obs: Mapping[str, Any],
    layout_snapshot: LayoutSnapshot | None,
    episode_seed: int,
) -> dict[str, Any]:
    policy.reset()
    obs0 = initial_obs
    libero_start_joints = _extract_joint_pos_from_obs(obs0, env_index=0)
    obs0_t = preprocess_observation(obs0)
    obs0_t["task"] = task_used
    obs0_proc = env_preprocessor(obs0_t)
    state0 = obs0_proc["observation.state"][0].detach().cpu().numpy().astype(np.float64)
    libero_episode_open_gripper_qpos = _extract_libero_gripper_qpos_from_state_vec(state0)
    libero_start_pose = _pose_from_state_vec(state0) if str(args.libero_pose_source).lower() == "state" else _extract_pose_from_obs(obs0, env_index=0)
    if str(args.startup_joints_mode).lower() == "libero_obs":
        startup_joint_values = libero_start_joints.tolist()
    else:
        startup_joint_values = _parse_joint_values(args.startup_joints, expected=len(UR5_DEFAULT_JOINTS))
    nominal_gazebo_start_pose = bridge.pose_from_joint_values(startup_joint_values)

    if bool(args.initialize_ur5_at_startup_joints):
        bridge.command_joint_values(startup_joint_values, timeout_sec=args.ros_ready_timeout)
        logging.info("UR5 init-to-startup-joints: q=%s", startup_joint_values)
        reached, reached_joints = bridge.wait_for_joint_values_close(
            target_joint_values=startup_joint_values,
            timeout_sec=max(float(args.ros_ready_timeout), float(args.init_settle_sec) + 0.5),
            tol_rad=float(args.command_joint_tol_rad),
            fresh_after_ns=bridge.last_trajectory_command_time_ns() or None,
        )
        if reached:
            logging.info(
                "UR5 startup joints reached within tolerance %.6f rad: q=%s",
                float(args.command_joint_tol_rad),
                reached_joints,
            )
        else:
            logging.warning(
                "UR5 startup joints did not settle within tolerance %.6f rad before rollout; last_q=%s",
                float(args.command_joint_tol_rad),
                reached_joints,
            )
        if (not reached) and float(args.init_settle_sec) > 0.0:
            time.sleep(float(args.init_settle_sec))
    else:
        logging.info("UR5 startup-joint initialization disabled.")

    fresh_after_ns = bridge.last_trajectory_command_time_ns() or None
    gazebo_start_js = bridge.wait_for_joint_state(
        timeout_sec=max(0.5, float(args.init_settle_sec) + 0.5),
        fresh_after_ns=fresh_after_ns,
        allow_stale=True,
    )
    gazebo_start_pose = bridge.get_latest_pose(timeout_sec=max(0.2, float(args.init_settle_sec) + 0.5), fresh_after_ns=fresh_after_ns)
    if gazebo_start_pose is None:
        raise RuntimeError("Failed to read Gazebo UR5 start pose after initialization.")
    gazebo_start_q = bridge.extract_q(gazebo_start_js)
    gazebo_start_joint_values = [
        float(gazebo_start_q[bridge.pin_joint_name_to_q_idx[name]]) for name in bridge.ur5_joint_names
    ]
    joint_diff = np.asarray(gazebo_start_joint_values, dtype=np.float64) - np.asarray(libero_start_joints, dtype=np.float64)

    frame_align_rot, frame_translation = _build_frame_map(
        libero_start_pose,
        gazebo_start_pose,
        rotation_mode=args.frame_align_rotation_mode,
    )
    world_to_render_rot = np.asarray(frame_align_rot, dtype=np.float64).T
    world_to_render_translation = -(world_to_render_rot @ np.asarray(frame_translation, dtype=np.float64))
    bridge.set_command_pose(gazebo_start_pose)

    nominal_vs_libero_pos_err_m, nominal_vs_libero_rot_err_rad = _pose_error(libero_start_pose, nominal_gazebo_start_pose)
    actual_vs_nominal_pos_err_m, actual_vs_nominal_rot_err_rad = _pose_error(nominal_gazebo_start_pose, gazebo_start_pose)
    actual_vs_libero_pos_err_m, actual_vs_libero_rot_err_rad = _pose_error(libero_start_pose, gazebo_start_pose)
    nominal_gazebo_start_pose_render = Pose(
        pos=(world_to_render_rot @ nominal_gazebo_start_pose.pos) + world_to_render_translation,
        rot=world_to_render_rot @ nominal_gazebo_start_pose.rot,
    )
    gazebo_start_pose_render = Pose(
        pos=(world_to_render_rot @ gazebo_start_pose.pos) + world_to_render_translation,
        rot=world_to_render_rot @ gazebo_start_pose.rot,
    )
    nominal_vs_libero_aligned_pos_err_m, nominal_vs_libero_aligned_rot_err_rad = _pose_error(
        libero_start_pose, nominal_gazebo_start_pose_render
    )
    actual_vs_libero_aligned_pos_err_m, actual_vs_libero_aligned_rot_err_rad = _pose_error(
        libero_start_pose, gazebo_start_pose_render
    )
    startup_alignment = StartupAlignmentDebug(
        startup_joints=[float(x) for x in startup_joint_values],
        libero_start_joints=[float(x) for x in libero_start_joints.tolist()],
        gazebo_start_joints=[float(x) for x in gazebo_start_joint_values],
        startup_joint_l2_err_rad=float(np.linalg.norm(joint_diff)),
        startup_joint_linf_err_rad=float(np.max(np.abs(joint_diff))),
        libero_start_pos=libero_start_pose.pos.tolist(),
        libero_start_quat_xyzw=_rot_to_quat_xyzw(libero_start_pose.rot).tolist(),
        nominal_gazebo_start_pos=nominal_gazebo_start_pose.pos.tolist(),
        nominal_gazebo_start_quat_xyzw=_rot_to_quat_xyzw(nominal_gazebo_start_pose.rot).tolist(),
        actual_gazebo_start_pos=gazebo_start_pose.pos.tolist(),
        actual_gazebo_start_quat_xyzw=_rot_to_quat_xyzw(gazebo_start_pose.rot).tolist(),
        nominal_vs_libero_pos_err_m=float(nominal_vs_libero_pos_err_m),
        nominal_vs_libero_rot_err_rad=float(nominal_vs_libero_rot_err_rad),
        actual_vs_nominal_pos_err_m=float(actual_vs_nominal_pos_err_m),
        actual_vs_nominal_rot_err_rad=float(actual_vs_nominal_rot_err_rad),
        actual_vs_libero_pos_err_m=float(actual_vs_libero_pos_err_m),
        actual_vs_libero_rot_err_rad=float(actual_vs_libero_rot_err_rad),
        frame_align_rotation_mode=str(args.frame_align_rotation_mode),
        frame_align_rot=np.asarray(frame_align_rot, dtype=np.float64).tolist(),
        frame_translation=np.asarray(frame_translation, dtype=np.float64).tolist(),
    )

    logging.info("=== Start Pose Alignment ===")
    logging.info("libero_start_pos=%s", libero_start_pose.pos.tolist())
    logging.info("libero_start_quat=%s", _rot_to_quat_xyzw(libero_start_pose.rot).tolist())
    logging.info("libero_start_joints=%s", libero_start_joints.tolist())
    logging.info("nominal_gazebo_start_pos=%s", nominal_gazebo_start_pose.pos.tolist())
    logging.info("nominal_gazebo_start_quat=%s", _rot_to_quat_xyzw(nominal_gazebo_start_pose.rot).tolist())
    logging.info("gazebo_start_pos=%s", gazebo_start_pose.pos.tolist())
    logging.info("gazebo_start_quat=%s", _rot_to_quat_xyzw(gazebo_start_pose.rot).tolist())
    logging.info("gazebo_start_joints=%s", gazebo_start_joint_values)
    logging.info(
        "startup_joint_err l2=%.6f rad linf=%.6f rad",
        startup_alignment.startup_joint_l2_err_rad,
        startup_alignment.startup_joint_linf_err_rad,
    )
    logging.info(
        "startup_err_nominal_vs_libero_raw pos=%.6f rot=%.6f | actual_vs_nominal_raw pos=%.6f rot=%.6f | actual_vs_libero_raw pos=%.6f rot=%.6f",
        nominal_vs_libero_pos_err_m,
        nominal_vs_libero_rot_err_rad,
        actual_vs_nominal_pos_err_m,
        actual_vs_nominal_rot_err_rad,
        actual_vs_libero_pos_err_m,
        actual_vs_libero_rot_err_rad,
    )
    logging.info(
        "startup_err_nominal_vs_libero_aligned pos=%.6f rot=%.6f | actual_vs_libero_aligned pos=%.6f rot=%.6f",
        nominal_vs_libero_aligned_pos_err_m,
        nominal_vs_libero_aligned_rot_err_rad,
        actual_vs_libero_aligned_pos_err_m,
        actual_vs_libero_aligned_rot_err_rad,
    )
    logging.info("frame_align_rotation_mode=%s", args.frame_align_rotation_mode)
    logging.info("frame_align_rot=%s", frame_align_rot.tolist())
    logging.info("frame_translation=%s", frame_translation.tolist())
    logging.info("============================")

    if bool(args.require_startup_alignment):
        if actual_vs_libero_aligned_pos_err_m > float(args.startup_pos_tol_m):
            raise RuntimeError(
                f"Gazebo start pose aligned position error {actual_vs_libero_aligned_pos_err_m:.6f} m exceeded tolerance {float(args.startup_pos_tol_m):.6f} m."
            )
        if actual_vs_libero_aligned_rot_err_rad > float(args.startup_rot_tol_rad):
            raise RuntimeError(
                f"Gazebo start pose aligned rotation error {actual_vs_libero_aligned_rot_err_rad:.6f} rad exceeded tolerance {float(args.startup_rot_tol_rad):.6f} rad."
            )

    jsonl_path = run_dir / f"episode_seed{episode_seed}_task{args.libero_task_id}.jsonl"
    libero_video_path = (run_dir / "libero_rollout.mp4") if args.record_video else None
    gazebo_video_path = (run_dir / "gazebo_rollout.mp4") if args.record_gazebo_video else None
    comparison_video_path = (run_dir / "comparison_rollout.mp4") if (args.record_video and args.record_gazebo_video and args.record_comparison_video) else None
    comparison_samples: list[np.ndarray] = []

    max_env_steps = env.call("_max_episode_steps")[0]
    hard_max = int(args.max_steps) if args.max_steps is not None else int(max_env_steps)
    logging.info("Rollout limits: hard_max=%s env_max_episode_steps=%s", hard_max, max_env_steps)

    done = np.array([False], dtype=bool)
    total_reward = np.zeros((1,), dtype=np.float32)
    step = 0
    pos_err_hist: list[float] = []
    rot_err_hist: list[float] = []
    delta_pos_err_hist: list[float] = []
    delta_rot_err_hist: list[float] = []
    source_cube_pos_hist: list[list[float]] = []
    target_bin_pos_hist: list[list[float]] = []
    first_tracking: TrajectoryTrackingDebug | None = None
    last_tracking: TrajectoryTrackingDebug | None = None

    action_trace_path.parent.mkdir(parents=True, exist_ok=True)
    if action_trace_path.exists():
        action_trace_path.unlink()

    libero_prev_pose = libero_start_pose
    gazebo_prev_pose = gazebo_start_pose

    autocast_ctx = (
        torch.autocast(device_type=device.type)
        if (use_amp and device.type in ("cuda", "mps"))
        else nullcontext()
    )

    recorder_libero = ObsVideoRecorder(libero_video_path, fps=args.video_fps).__enter__() if libero_video_path else None
    recorder_gazebo = ObsVideoRecorder(gazebo_video_path, fps=args.video_fps).__enter__() if gazebo_video_path else None
    recorder_compare = ObsVideoRecorder(comparison_video_path, fps=args.video_fps).__enter__() if comparison_video_path else None
    pixel_key = _pick_pixel_key(args.video_camera, obs0["pixels"]) if args.record_video else None
    gazebo_video_source = "overhead" if str(args.video_camera) == "agentview_image" else "wrist"
    gazebo_last_frame_ns = 0
    source_cube_name = None
    source_cube_xy = None
    target_bin_name = None
    target_bin_xy = None
    if layout_snapshot is not None:
        source_cube_name = layout_snapshot.layout_meta.get("source_cube_name")
        if source_cube_name is not None:
            source_cube_xy = layout_snapshot.cubes_xy.get(str(source_cube_name))
        target_bin_name = layout_snapshot.layout_meta.get("target_bin_name")
        if target_bin_name is not None:
            target_bin_xy = layout_snapshot.bins_xy.get(str(target_bin_name))
    gazebo_renderer = GazeboStateRenderer(
        bridge=bridge,
        layout_snapshot=layout_snapshot,
        reference_pose=libero_start_pose,
        world_to_render_rot=world_to_render_rot,
        world_to_render_translation=world_to_render_translation,
    )
    gazebo_render_mode_counts = {"raw": 0, "state_render": 0, "missing": 0}
    gazebo_render_fallback_logged = False
    start_pair_path = run_dir / "start_pair.png"
    end_pair_path = run_dir / "end_pair.png"
    first_pair_written = False
    ran_post_success_tail = False

    try:
        with open(jsonl_path, "w", encoding="utf-8") as step_log:
            obs = obs0
            while step < hard_max and (not np.all(done)):
                t0 = time.perf_counter()

                libero_frame = None
                gazebo_frame = None
                if recorder_libero is not None and pixel_key is not None and (step % max(1, int(args.frame_every)) == 0):
                    libero_frame = _frame_from_obs(obs, pixel_key=pixel_key, env_index=0, rotate_deg=int(args.video_rotate))
                    recorder_libero.add_frame(libero_frame)
                if recorder_gazebo is not None and (step % max(1, int(args.frame_every)) == 0):
                    gazebo_frame_raw, gazebo_last_frame_ns = bridge.wait_for_latest_rgb(
                        gazebo_video_source,
                        timeout_sec=0.5,
                        fresh_after_ns=(gazebo_last_frame_ns if gazebo_last_frame_ns > 0 else None),
                        allow_stale=True,
                    )
                    if gazebo_frame_raw is not None and (not _frame_is_blank_or_flat(gazebo_frame_raw)):
                        gazebo_frame = _rotate_rgb(gazebo_frame_raw, int(args.gazebo_video_rotate))
                        gazebo_frame = _flip_rgb(gazebo_frame, str(args.gazebo_video_flip))
                        gazebo_render_mode_counts["raw"] += 1
                    else:
                        gazebo_frame = gazebo_renderer.render_current(timeout_sec=0.2)
                        if gazebo_frame is not None:
                            gazebo_render_mode_counts["state_render"] += 1
                            bridge.publish_debug_rgb(gazebo_frame)
                            if not gazebo_render_fallback_logged:
                                logging.warning(
                                    "Gazebo RGB topic %s is blank/flat; using live joint-state rendering for rollout video.",
                                    args.gazebo_overhead_topic if gazebo_video_source == "overhead" else args.gazebo_wrist_topic,
                                )
                                gazebo_render_fallback_logged = True
                        else:
                            gazebo_render_mode_counts["missing"] += 1
                    if gazebo_frame is not None:
                        recorder_gazebo.add_frame(gazebo_frame)
                if recorder_compare is not None and libero_frame is not None and gazebo_frame is not None:
                    pair = _make_side_by_side(libero_frame, gazebo_frame)
                    recorder_compare.add_frame(pair)
                    if step % max(1, int(args.comparison_sample_every)) == 0:
                        comparison_samples.append(pair)
                    if not first_pair_written:
                        _write_contact_sheet(start_pair_path, [pair])
                        first_pair_written = True
                    _write_contact_sheet(end_pair_path, [pair])

                obs_t = preprocess_observation(obs)
                obs_t["task"] = task_used
                obs_t = env_preprocessor(obs_t)
                state_vec = obs_t["observation.state"][0].detach().cpu().numpy().astype(np.float64)
                libero_pose = _pose_from_state_vec(state_vec) if str(args.libero_pose_source).lower() == "state" else _extract_pose_from_obs(obs, env_index=0)
                obs_model = preprocessor(obs_t)

                with torch.inference_mode(), autocast_ctx:
                    action_t = policy.select_action(obs_model)
                action_t = postprocessor(action_t)
                action_t = env_postprocessor({"action": action_t})["action"]
                action_np = action_t.detach().cpu().numpy()
                action_0 = np.asarray(action_np[0], dtype=np.float64)

                obs_next, reward, terminated, truncated, info = env.step(action_np)
                libero_next_joints = _extract_joint_pos_from_obs(obs_next, env_index=0)
                libero_next_gripper_qpos = None
                gripper_target_override = None
                if str(args.libero_pose_source).lower() == "state":
                    obs_next_t = preprocess_observation(obs_next)
                    obs_next_t["task"] = task_used
                    obs_next_t = env_preprocessor(obs_next_t)
                    state_next = obs_next_t["observation.state"][0].detach().cpu().numpy().astype(np.float64)
                    libero_next_pose = _pose_from_state_vec(state_next)
                    libero_next_gripper_qpos = _extract_libero_gripper_qpos_from_state_vec(state_next)
                    gripper_target_override = _gazebo_gripper_target_from_libero_qpos(
                        libero_next_gripper_qpos,
                        gazebo_open=float(args.gripper_open),
                        gazebo_closed=float(args.gripper_closed),
                        open_qpos=libero_episode_open_gripper_qpos,
                    )
                else:
                    libero_next_pose = _extract_pose_from_obs(obs_next, env_index=0)

                mapped_libero_next_pose = _map_libero_pose(libero_next_pose, frame_align_rot, frame_translation)
                if str(args.command_source) == "libero_next_joints":
                    ros_debug = bridge.apply_target_joints(
                        joint_values=libero_next_joints,
                        gripper_action=float(action_0[6]),
                        gripper_target_override=gripper_target_override,
                        send_gripper=bool(args.send_gripper),
                    )
                elif str(args.command_source) == "libero_next_pose":
                    ros_debug = bridge.apply_target_pose(
                        target_pose=mapped_libero_next_pose,
                        gripper_action=float(action_0[6]),
                        gripper_target_override=gripper_target_override,
                        ik_damping=float(args.ik_damping),
                        ik_max_iters=int(args.ik_max_iters),
                        ik_tol=float(args.ik_tol),
                        ik_orientation_weight=float(args.ik_orientation_weight),
                        ik_fallback_scales=_parse_float_list(args.ik_fallback_scales),
                        random_restarts=int(args.ik_step_random_restarts),
                        send_gripper=bool(args.send_gripper),
                    )
                else:
                    ros_debug = bridge.apply_action_delta(
                        action=action_0,
                        frame_align_rot=frame_align_rot,
                        delta_reference=str(args.delta_reference),
                        pos_scale=float(args.pos_scale),
                        rot_scale=float(args.rot_scale),
                        ik_damping=float(args.ik_damping),
                        ik_max_iters=int(args.ik_max_iters),
                        ik_tol=float(args.ik_tol),
                        ik_fallback_scales=_parse_float_list(args.ik_fallback_scales),
                        ik_orientation_weight=float(args.ik_orientation_weight),
                        send_gripper=bool(args.send_gripper),
                    )

                fresh_after_ns = bridge.last_trajectory_command_time_ns() or None
                gazebo_pose = gazebo_prev_pose
                if ros_debug.ik_success:
                    target_pose = Pose(
                        pos=np.asarray(ros_debug.target_pos_world_m, dtype=np.float64),
                        rot=_quat_xyzw_to_rot(np.asarray(ros_debug.target_quat_xyzw, dtype=np.float64)),
                    )
                    if str(args.command_source) == "libero_next_joints" and ros_debug.q_target is not None:
                        bridge.wait_for_joint_values_close(
                            target_joint_values=ros_debug.q_target,
                            timeout_sec=max(float(args.trajectory_time_sec) + 0.25, float(args.ur5_settle_sec) + 0.1),
                            tol_rad=float(args.command_joint_tol_rad),
                            fresh_after_ns=fresh_after_ns,
                        )
                        gazebo_pose_close = bridge.get_latest_pose(
                            timeout_sec=max(float(args.trajectory_time_sec) + 0.25, float(args.ur5_settle_sec) + 0.1),
                            fresh_after_ns=fresh_after_ns,
                        )
                        gazebo_pose = gazebo_pose_close if gazebo_pose_close is not None else gazebo_prev_pose
                    else:
                        reached, gazebo_pose_close = bridge.wait_for_pose_close(
                            target=target_pose,
                            timeout_sec=max(float(args.trajectory_time_sec) + 0.25, float(args.ur5_settle_sec) + 0.1),
                            pos_tol_m=float(args.command_pos_tol_m),
                            rot_tol_rad=float(args.command_rot_tol_rad),
                            fresh_after_ns=fresh_after_ns,
                        )
                        gazebo_pose = gazebo_pose_close if gazebo_pose_close is not None else gazebo_prev_pose
                        if (not reached) and float(args.ur5_settle_sec) > 0.0:
                            time.sleep(float(args.ur5_settle_sec))
                else:
                    if float(args.ur5_settle_sec) > 0.0:
                        time.sleep(float(args.ur5_settle_sec))
                    gazebo_pose_latest = bridge.get_latest_pose(
                        timeout_sec=max(0.2, float(args.ur5_settle_sec) + 0.1),
                        fresh_after_ns=fresh_after_ns,
                    )
                    if gazebo_pose_latest is not None:
                        gazebo_pose = gazebo_pose_latest

                grasp_assist = bridge.update_grasp_assist(
                    enabled=bool(args.gazebo_grasp_assist),
                    source_entity_name=(str(source_cube_name) if source_cube_name is not None else None),
                    source_xy=source_cube_xy,
                    attach_dist_tol_m=float(args.gazebo_grasp_assist_dist_tol_m),
                )
                source_cube_state = (
                    bridge.get_entity_state_world(str(source_cube_name)) if source_cube_name is not None else None
                )
                target_bin_state = (
                    bridge.get_entity_state_world(str(target_bin_name)) if target_bin_name is not None else None
                )
                source_cube_pos = source_cube_state[0].tolist() if source_cube_state is not None else None
                source_cube_quat = source_cube_state[1].tolist() if source_cube_state is not None else None
                target_bin_pos = target_bin_state[0].tolist() if target_bin_state is not None else None
                target_bin_quat = target_bin_state[1].tolist() if target_bin_state is not None else None
                if source_cube_pos is not None:
                    source_cube_pos_hist.append([float(v) for v in source_cube_pos])
                if target_bin_pos is not None:
                    target_bin_pos_hist.append([float(v) for v in target_bin_pos])

                absolute_pos_err = float(np.linalg.norm(gazebo_pose.pos - mapped_libero_next_pose.pos))
                absolute_rot_err = float(_rot_error_rad(gazebo_pose.rot, mapped_libero_next_pose.rot))

                gazebo_delta_pos = gazebo_pose.pos - gazebo_prev_pose.pos
                gazebo_delta_rot = _matrix_to_axis_angle(gazebo_prev_pose.rot.T @ gazebo_pose.rot)
                libero_delta_pos = frame_align_rot @ (libero_next_pose.pos - libero_pose.pos)
                libero_delta_rot = frame_align_rot @ _matrix_to_axis_angle(libero_pose.rot.T @ libero_next_pose.rot)
                delta_pos_err = float(np.linalg.norm(gazebo_delta_pos - libero_delta_pos))
                delta_rot_err = float(np.linalg.norm(gazebo_delta_rot - libero_delta_rot))

                tracking = TrajectoryTrackingDebug(
                    libero_pose_pos=libero_pose.pos.tolist(),
                    libero_next_pose_pos=libero_next_pose.pos.tolist(),
                    libero_next_pose_quat_xyzw=_rot_to_quat_xyzw(libero_next_pose.rot).tolist(),
                    gazebo_target_pos=ros_debug.target_pos_world_m,
                    gazebo_target_quat_xyzw=ros_debug.target_quat_xyzw,
                    gazebo_pose_pos=gazebo_pose.pos.tolist(),
                    gazebo_pose_quat_xyzw=_rot_to_quat_xyzw(gazebo_pose.rot).tolist(),
                    absolute_pos_err_m=absolute_pos_err,
                    absolute_rot_err_rad=absolute_rot_err,
                    gazebo_observed_delta_pos_m=gazebo_delta_pos.tolist(),
                    gazebo_observed_delta_rot_axis_angle_rad=gazebo_delta_rot.tolist(),
                    libero_observed_delta_pos_m=libero_delta_pos.tolist(),
                    libero_observed_delta_rot_axis_angle_rad=libero_delta_rot.tolist(),
                    delta_pos_err_m=delta_pos_err,
                    delta_rot_err_rad=delta_rot_err,
                )
                if first_tracking is None:
                    first_tracking = tracking
                last_tracking = tracking

                pos_err_hist.append(absolute_pos_err)
                rot_err_hist.append(absolute_rot_err)
                delta_pos_err_hist.append(delta_pos_err)
                delta_rot_err_hist.append(delta_rot_err)

                info_done = np.zeros_like(done, dtype=bool)
                info_success = np.zeros_like(done, dtype=bool)
                if isinstance(info, Mapping):
                    if "done" in info:
                        try:
                            info_done = np.asarray(info["done"], dtype=bool).reshape(done.shape)
                        except Exception:
                            pass
                    if "is_success" in info:
                        try:
                            info_success = np.asarray(info["is_success"], dtype=bool).reshape(done.shape)
                        except Exception:
                            pass
                env_done_signal = np.asarray(terminated, dtype=bool) | np.asarray(truncated, dtype=bool) | info_done
                done = done | env_done_signal | info_success
                total_reward += reward.astype(np.float32)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                row = {
                    "t_ms": _now_ms(),
                    "step": step,
                    "task": task_used[0],
                    "policy_observation_state_libero": state_vec.tolist(),
                    "policy_observation_joints_libero": _extract_joint_pos_from_obs(obs, env_index=0).tolist(),
                    "policy_action_raw_unnormalized": action_0.tolist(),
                    "policy_action_layout": "[dx, dy, dz, droll, dpitch, dyaw, gripper]",
                    "ros_command": _jsonable(ros_debug),
                    "tracking": _jsonable(tracking),
                    "libero_next_joints": libero_next_joints.tolist(),
                    "libero_next_gripper_qpos": (_jsonable(libero_next_gripper_qpos) if libero_next_gripper_qpos is not None else None),
                    "gazebo_source_cube_world_pos": source_cube_pos,
                    "gazebo_source_cube_world_quat_xyzw": source_cube_quat,
                    "gazebo_target_bin_world_pos": target_bin_pos,
                    "gazebo_target_bin_world_quat_xyzw": target_bin_quat,
                    "reward": reward.tolist(),
                    "grasp_assist": _jsonable(grasp_assist),
                    "terminated": terminated.tolist(),
                    "truncated": truncated.tolist(),
                    "env_success_signal": info_success.tolist(),
                    "done": done.tolist(),
                    "latency_ms": dt_ms,
                    "info": _jsonable(info),
                }
                step_log.write(json.dumps(row, default=_jsonable) + "\n")
                step_log.flush()

                action_trace_row = {
                    "step": step,
                    "seed": int(episode_seed),
                    "task_id": int(args.libero_task_id),
                    "task": task_used[0],
                    "checkpoint": str(args.policy_path),
                    "policy_action_raw_unnormalized": action_0.tolist(),
                    "delta_pos_world_m": ros_debug.delta_pos_world_m,
                    "delta_rot_axis_angle_rad": ros_debug.delta_rot_axis_angle_rad,
                    "target_pos_world_m": ros_debug.target_pos_world_m,
                    "target_quat_xyzw": ros_debug.target_quat_xyzw,
                    "target_joint_values": ros_debug.q_target,
                    "gripper_action": float(ros_debug.gripper_action),
                    "gripper_target": ros_debug.gripper_target,
                    "libero_next_gripper_qpos": (_jsonable(libero_next_gripper_qpos) if libero_next_gripper_qpos is not None else None),
                    "ik_success": bool(ros_debug.ik_success),
                    "ik_scale": float(ros_debug.ik_scale),
                }
                _append_jsonl(action_trace_path, action_trace_row)

                if (step % max(1, int(args.print_every))) == 0:
                    logging.info(
                        "step=%s action=%s ik_success=%s reward=%.4f done=%s success=%s abs_pos_err=%.4fm abs_rot_err=%.4frad delta_pos_err=%.4fm delta_rot_err=%.4frad",
                        step,
                        [round(float(x), 4) for x in action_0.tolist()],
                        bool(ros_debug.ik_success),
                        float(reward[0]),
                        bool(done[0]),
                        bool(info_success[0]),
                        absolute_pos_err,
                        absolute_rot_err,
                        delta_pos_err,
                        delta_rot_err,
                    )

                obs = obs_next
                libero_prev_pose = libero_pose
                gazebo_prev_pose = gazebo_pose
                step += 1

            if bool(done[0]) and float(total_reward[0]) > 0.0:
                _run_post_success_tail(
                    args=args,
                    bridge=bridge,
                    recorder_gazebo=recorder_gazebo,
                    gazebo_renderer=gazebo_renderer,
                    gazebo_video_source=gazebo_video_source,
                    render_mode_counts=gazebo_render_mode_counts,
                    startup_joint_values=[float(x) for x in startup_joint_values],
                    source_cube_name=(str(source_cube_name) if source_cube_name is not None else None),
                    source_cube_xy=source_cube_xy,
                )
                ran_post_success_tail = True
    finally:
        if recorder_libero is not None:
            recorder_libero.__exit__(None, None, None)
        if recorder_gazebo is not None:
            recorder_gazebo.__exit__(None, None, None)
        if recorder_compare is not None:
            recorder_compare.__exit__(None, None, None)

    libero_frames_written = int(recorder_libero.frames_written) if recorder_libero is not None else 0
    gazebo_frames_written = int(recorder_gazebo.frames_written) if recorder_gazebo is not None else 0
    comparison_frames_written = int(recorder_compare.frames_written) if recorder_compare is not None else 0
    if args.record_gazebo_video and gazebo_frames_written == 0:
        logging.warning(
            "No Gazebo camera frames were captured from topics overhead=%s wrist=%s during the rollout. "
            "Trajectory replay was still verified from joint-state tracking.",
            args.gazebo_overhead_topic,
            args.gazebo_wrist_topic,
        )

    _write_contact_sheet(run_dir / "comparison_contact_sheet.png", comparison_samples)
    action_trace_meta = {
        "action_trace_path": str(action_trace_path),
        "seed": int(episode_seed),
        "task_id": int(args.libero_task_id),
        "task": task_used[0],
        "checkpoint": str(args.policy_path),
        "steps": int(step),
        "run_dir": str(run_dir),
    }
    (action_trace_path.with_suffix(".meta.json")).write_text(
        json.dumps(action_trace_meta, indent=2, default=_jsonable), encoding="utf-8"
    )

    return {
        "steps": step,
        "done": done.tolist(),
        "total_reward": total_reward.tolist(),
        "jsonl_path": str(jsonl_path),
        "libero_video_path": str(libero_video_path) if libero_video_path else None,
        "gazebo_video_path": str(gazebo_video_path) if gazebo_video_path else None,
        "comparison_video_path": str(comparison_video_path) if comparison_video_path else None,
        "startup_alignment": _jsonable(startup_alignment),
        "tracking_summary": {
            "absolute_pos_err_mean_m": float(np.mean(pos_err_hist)) if pos_err_hist else None,
            "absolute_pos_err_max_m": float(np.max(pos_err_hist)) if pos_err_hist else None,
            "absolute_rot_err_mean_rad": float(np.mean(rot_err_hist)) if rot_err_hist else None,
            "absolute_rot_err_max_rad": float(np.max(rot_err_hist)) if rot_err_hist else None,
            "delta_pos_err_mean_m": float(np.mean(delta_pos_err_hist)) if delta_pos_err_hist else None,
            "delta_pos_err_max_m": float(np.max(delta_pos_err_hist)) if delta_pos_err_hist else None,
            "delta_rot_err_mean_rad": float(np.mean(delta_rot_err_hist)) if delta_rot_err_hist else None,
            "delta_rot_err_max_rad": float(np.max(delta_rot_err_hist)) if delta_rot_err_hist else None,
            "first": _jsonable(first_tracking),
            "last": _jsonable(last_tracking),
        },
        "gazebo_object_summary": {
            "source_cube_first_world_pos": source_cube_pos_hist[0] if source_cube_pos_hist else None,
            "source_cube_last_world_pos": source_cube_pos_hist[-1] if source_cube_pos_hist else None,
            "source_cube_max_world_z": (float(max(pos[2] for pos in source_cube_pos_hist)) if source_cube_pos_hist else None),
            "source_cube_min_world_z": (float(min(pos[2] for pos in source_cube_pos_hist)) if source_cube_pos_hist else None),
            "target_bin_last_world_pos": target_bin_pos_hist[-1] if target_bin_pos_hist else None,
            "source_cube_to_target_bin_xy_dist_m": (
                float(
                    np.linalg.norm(
                        np.asarray(source_cube_pos_hist[-1][:2], dtype=np.float64)
                        - np.asarray(target_bin_pos_hist[-1][:2], dtype=np.float64)
                    )
                )
                if source_cube_pos_hist and target_bin_pos_hist
                else None
            ),
        },
        "video_summary": {
            "libero_frames_written": libero_frames_written,
            "gazebo_frames_written": gazebo_frames_written,
            "comparison_frames_written": comparison_frames_written,
            "gazebo_render_mode_counts": gazebo_render_mode_counts,
        },
        "action_trace_path": str(action_trace_path),
        "comparison_contact_sheet": str(run_dir / "comparison_contact_sheet.png"),
        "start_pair_path": str(start_pair_path) if start_pair_path.exists() else None,
        "end_pair_path": str(end_pair_path) if end_pair_path.exists() else None,
        "post_success_tail_ran": bool(ran_post_success_tail),
    }


def run_action_replay(
    *,
    args: argparse.Namespace,
    bridge: UR5GazeboActionBridge,
    run_dir: Path,
    replay_path: Path,
    layout_snapshot: LayoutSnapshot | None,
) -> dict[str, Any]:
    rows = _load_replay_steps(replay_path)
    if not rows:
        raise ValueError(f"Replay trace is empty: {replay_path}")
    gazebo_video_path = (run_dir / "gazebo_replay.mp4") if args.record_gazebo_video else None
    recorder = ObsVideoRecorder(gazebo_video_path, fps=args.video_fps).__enter__() if gazebo_video_path else None
    gazebo_render_mode_counts = {"raw": 0, "state_render": 0, "missing": 0}
    source_cube_name = None
    source_cube_xy = None
    startup_joint_values = _parse_joint_values(args.startup_joints, expected=len(UR5_DEFAULT_JOINTS))
    if layout_snapshot is not None:
        source_cube_name = layout_snapshot.layout_meta.get("source_cube_name")
        if source_cube_name is not None:
            source_cube_xy = layout_snapshot.cubes_xy.get(str(source_cube_name))
    try:
        if bool(args.initialize_ur5_at_startup_joints):
            bridge.command_joint_values(startup_joint_values, timeout_sec=args.ros_ready_timeout)
            if float(args.init_settle_sec) > 0.0:
                time.sleep(float(args.init_settle_sec))
        for row in rows:
            if row.target_joint_values is not None:
                ok = bridge.command_joint_values(
                    np.asarray(row.target_joint_values, dtype=np.float64).reshape(-1).tolist(),
                    timeout_sec=float(args.ros_ready_timeout),
                )
                used_scale = 1.0
                ori_weight = float(args.ik_orientation_weight)
                fresh_after_ns = bridge.last_trajectory_command_time_ns() or None
                bridge.wait_for_joint_values_close(
                    target_joint_values=np.asarray(row.target_joint_values, dtype=np.float64).reshape(-1).tolist(),
                    timeout_sec=max(float(args.trajectory_time_sec) + 0.25, float(args.ur5_settle_sec) + 0.1),
                    tol_rad=float(args.command_joint_tol_rad),
                    fresh_after_ns=fresh_after_ns,
                )
            else:
                target_pose = Pose(pos=row.target_pos_world_m.copy(), rot=_quat_xyzw_to_rot(row.target_quat_xyzw))
                ok, used_scale, ori_weight = bridge.move_to_pose_with_fallback(
                    target=target_pose,
                    damping=float(args.ik_damping),
                    max_iters=int(args.ik_max_iters),
                    tol=float(args.ik_tol),
                    timeout_sec=float(args.ros_ready_timeout),
                    fallback_scales=_parse_float_list(args.ik_fallback_scales),
                    orientation_weight=float(args.ik_orientation_weight),
                    allow_orientation_relaxation=bool(args.ik_allow_orientation_relaxation),
                    random_restarts=int(args.ik_step_random_restarts),
                )
            if bool(args.send_gripper):
                gripper_target_override = None
                if row.libero_next_gripper_qpos is not None:
                    gripper_target_override = _gazebo_gripper_target_from_libero_qpos(
                        row.libero_next_gripper_qpos,
                        gazebo_open=float(args.gripper_open),
                        gazebo_closed=float(args.gripper_closed),
                    )
                bridge.send_gripper(float(row.gripper_action), target_override=gripper_target_override)
            grasp_assist = bridge.update_grasp_assist(
                enabled=bool(args.gazebo_grasp_assist),
                source_entity_name=(str(source_cube_name) if source_cube_name is not None else None),
                source_xy=source_cube_xy,
                attach_dist_tol_m=float(args.gazebo_grasp_assist_dist_tol_m),
            )
            if float(args.ur5_settle_sec) > 0.0:
                time.sleep(float(args.ur5_settle_sec))
            if recorder is not None:
                frame, _ = bridge.wait_for_latest_rgb("overhead", timeout_sec=0.5, fresh_after_ns=None, allow_stale=True)
                if frame is not None:
                    recorder.add_frame(_rotate_rgb(frame, int(args.gazebo_video_rotate)))
            logging.info(
                "replay_step=%s ik_success=%s ik_scale=%.2f ori_weight=%.2f target_pos=%s",
                int(row.step),
                bool(ok),
                float(used_scale),
                float(ori_weight),
                [round(float(x), 4) for x in row.target_pos_world_m.tolist()],
            )
            if grasp_assist.state in {"attached", "released", "attach_service_failed"}:
                logging.info("replay_grasp_assist=%s", _jsonable(grasp_assist))
        _run_post_success_tail(
            args=args,
            bridge=bridge,
            recorder_gazebo=recorder,
            gazebo_renderer=None,
            gazebo_video_source="overhead",
            render_mode_counts=gazebo_render_mode_counts,
            startup_joint_values=[float(x) for x in startup_joint_values],
            source_cube_name=(str(source_cube_name) if source_cube_name is not None else None),
            source_cube_xy=source_cube_xy,
        )
    finally:
        if recorder is not None:
            recorder.__exit__(None, None, None)
    return {
        "replay_path": str(replay_path),
        "steps": len(rows),
        "gazebo_video_path": str(gazebo_video_path) if gazebo_video_path else None,
        "video_summary": {"gazebo_render_mode_counts": gazebo_render_mode_counts},
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-path", default=None, help="HF repo id OR local path. Required unless --replay-actions-jsonl is used.")
    ap.add_argument("--replay-actions-jsonl", default=None, help="Replay an existing latest_policy_actions.jsonl file instead of running SmolVLA inference.")
    ap.add_argument("--replay-layout-json", default=None, help="Optional JSON containing layout_snapshot for replay runs.")
    ap.add_argument("--device", default="cuda", help="cuda/cpu (or cuda:0)")
    ap.add_argument("--amp", action="store_true", help="Use autocast mixed precision during inference")

    ap.add_argument("--libero-suite", default="libero_ur5_cube_sorting")
    ap.add_argument("--libero-task-id", type=int, default=0)
    ap.add_argument("--camera-name", default="agentview_image,robot0_eye_in_hand_image")
    ap.add_argument("--robot", default=None)
    ap.add_argument("--init-states", default="false")
    ap.add_argument("--control-mode", default="relative", choices=["relative", "absolute"])
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--observation-width", type=int, default=256)
    ap.add_argument("--observation-height", type=int, default=256)
    ap.add_argument("--episode-length", type=int, default=250)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--episode-count",
        type=int,
        default=1,
        help=(
            "Number of episodes to run in one process when --seed-list is not provided. "
            "Use 0 to keep the policy, ROS bridge, LIBERO env, and Gazebo stack loaded until interrupted."
        ),
    )
    ap.add_argument("--seed-stride", type=int, default=1, help="Seed increment between episodes when --episode-count>1 and the layout source is not real.")
    ap.add_argument("--seed-list", default=None, help="Comma-separated seed list for multi-episode batch runs. The policy and Gazebo stack stay loaded once.")
    ap.add_argument("--seed-list-file", default=None, help="Text file with one seed per line for multi-episode batch runs.")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--n-envs", type=int, default=1)
    ap.add_argument("--print-every", type=int, default=1)
    ap.add_argument("--libero-pose-source", default="state", choices=["state", "robot_state"])

    ap.add_argument("--joint-state-topic", default="/joint_states")
    ap.add_argument("--trajectory-topic", default="/joint_trajectory_controller/joint_trajectory")
    ap.add_argument("--trajectory-command-mode", default="action", choices=["action", "topic", "auto"])
    ap.add_argument("--ur5-joint-names", default=",".join(UR5_DEFAULT_JOINTS))
    ap.add_argument("--gripper-joint-names", default=",".join(GRIPPER_DEFAULT_JOINTS))
    # Use the real UR5 tool frame for motion/control. `EE_robotiq_2f85` is a
    # tiny helper link added only for the attach plugin and sits near the
    # closed-gripper midpoint, not at the general control frame for open/approach poses.
    ap.add_argument("--ee-frame", default="tool0")
    ap.add_argument("--ur5-xacro-path", default=None)
    ap.add_argument("--ros-ready-timeout", type=float, default=20.0)
    ap.add_argument("--trajectory-time-sec", type=float, default=2.0)
    ap.add_argument("--command-pos-tol-m", type=float, default=0.008)
    ap.add_argument("--command-rot-tol-rad", type=float, default=0.08)
    ap.add_argument("--command-joint-tol-rad", type=float, default=0.02)

    ap.add_argument("--pos-scale", type=float, default=0.016)
    ap.add_argument("--rot-scale", type=float, default=0.2)
    ap.add_argument("--delta-reference", default="current", choices=["current", "commanded"])
    ap.add_argument("--command-source", default="libero_next_joints", choices=["libero_next_joints", "libero_next_pose", "action_delta"])
    ap.add_argument("--ik-damping", type=float, default=0.01)
    ap.add_argument("--ik-max-iters", type=int, default=120)
    ap.add_argument("--ik-tol", type=float, default=1e-4)
    ap.add_argument("--ik-orientation-weight", type=float, default=1.0)
    ap.add_argument("--ik-allow-orientation-relaxation", dest="ik_allow_orientation_relaxation", action="store_true", default=False)
    ap.add_argument("--ik-no-orientation-relaxation", dest="ik_allow_orientation_relaxation", action="store_false")
    ap.add_argument("--ik-fallback-scales", default="1.0,0.5,0.25,0.1")
    ap.add_argument("--ik-step-random-restarts", type=int, default=16)

    ap.add_argument("--workspace-x-min", type=float, default=-0.65)
    ap.add_argument("--workspace-x-max", type=float, default=0.35)
    ap.add_argument("--workspace-y-min", type=float, default=-0.55)
    ap.add_argument("--workspace-y-max", type=float, default=0.55)
    ap.add_argument("--workspace-z-min", type=float, default=0.75)
    ap.add_argument("--workspace-z-max", type=float, default=1.35)

    ap.add_argument("--send-gripper", dest="send_gripper", action="store_true", default=True)
    ap.add_argument("--no-send-gripper", dest="send_gripper", action="store_false")
    ap.add_argument("--gripper-open", type=float, default=-0.05)
    ap.add_argument("--gripper-closed", type=float, default=0.80285)
    ap.add_argument("--gripper-threshold", type=float, default=0.0)
    ap.add_argument("--gripper-max-effort", type=float, default=12.0)
    ap.add_argument("--gripper-hysteresis", type=float, default=0.05)
    ap.add_argument("--gripper-max-delta-per-step", type=float, default=0.04)

    ap.add_argument("--initialize-ur5-at-startup-joints", dest="initialize_ur5_at_startup_joints", action="store_true", default=True)
    ap.add_argument("--no-initialize-ur5-at-startup-joints", dest="initialize_ur5_at_startup_joints", action="store_false")
    ap.add_argument("--startup-joints-mode", default="libero_obs", choices=["libero_obs", "arg"])
    ap.add_argument(
        "--startup-joints",
        default=",".join(str(v) for v in UR5E_LIBERO_DEFAULT_INIT_QPOS),
        help=(
            "Comma-separated 6-value UR5 Gazebo startup joint preset. "
            "When --startup-joints-mode=libero_obs, the current LIBERO reset joints are used instead of this argument. "
            f"Gazebo raw controller startup is {','.join(str(v) for v in UR5_GAZEBO_STARTUP_QPOS)} and robosuite UR5e default is {','.join(str(v) for v in UR5E_LIBERO_DEFAULT_INIT_QPOS)}."
        ),
    )
    ap.add_argument("--init-settle-sec", type=float, default=2.0)
    ap.add_argument("--ur5-settle-sec", type=float, default=0.10)

    ap.add_argument("--auto-launch-gazebo", dest="auto_launch_gazebo", action="store_true", default=True)
    ap.add_argument("--no-auto-launch-gazebo", dest="auto_launch_gazebo", action="store_false")
    ap.add_argument(
        "--ros-domain-id",
        type=int,
        default=11,
        help=(
            "ROS domain used by this Gazebo runner and any Gazebo subprocess it launches. "
            "Keep this different from the URSim / real-robot replay domain."
        ),
    )
    ap.add_argument("--gazebo-gui", default="true")
    ap.add_argument("--gazebo-headless", default="false")
    ap.add_argument("--restart-gazebo", dest="restart_gazebo", action="store_true", default=True)
    ap.add_argument("--no-restart-gazebo", dest="restart_gazebo", action="store_false")
    ap.add_argument("--force-gzclient", action="store_true")
    ap.add_argument("--gazebo-warmup-sec", type=float, default=4.0)
    ap.add_argument("--shutdown-launched-gazebo", dest="shutdown_launched_gazebo", action="store_true", default=True)
    ap.add_argument("--keep-launched-gazebo", dest="shutdown_launched_gazebo", action="store_false")
    ap.add_argument("--gazebo-overhead-topic", default="/agentview_image/image_raw")
    ap.add_argument("--gazebo-wrist-topic", default="/robot0_eye_in_hand_image/image_raw")
    ap.add_argument("--gazebo-grasp-assist", dest="gazebo_grasp_assist", action="store_true", default=False)
    ap.add_argument("--no-gazebo-grasp-assist", dest="gazebo_grasp_assist", action="store_false")
    ap.add_argument("--gazebo-grasp-assist-dist-tol-m", type=float, default=0.07)

    ap.add_argument("--outdir", default="outputs/gazebo")
    ap.add_argument("--run-name", default="smolvla_ur5_gazebo")
    ap.add_argument("--record-video", dest="record_video", action="store_true", default=True)
    ap.add_argument("--no-record-video", dest="record_video", action="store_false")
    ap.add_argument("--record-gazebo-video", dest="record_gazebo_video", action="store_true", default=True)
    ap.add_argument("--no-record-gazebo-video", dest="record_gazebo_video", action="store_false")
    ap.add_argument("--record-comparison-video", dest="record_comparison_video", action="store_true", default=True)
    ap.add_argument("--no-record-comparison-video", dest="record_comparison_video", action="store_false")
    ap.add_argument("--video-camera", default="agentview_image")
    ap.add_argument("--video-fps", type=int, default=10)
    ap.add_argument("--video-rotate", type=int, default=180, choices=[0, 90, 180, 270])
    ap.add_argument("--gazebo-video-rotate", type=int, default=0, choices=[0, 90, 180, 270])
    ap.add_argument("--gazebo-video-flip", default="horizontal", choices=["none", "horizontal", "vertical", "both"])
    ap.add_argument("--frame-every", type=int, default=1)
    ap.add_argument("--comparison-sample-every", type=int, default=25)
    ap.add_argument("--post-success-open-frames", type=int, default=10)
    ap.add_argument("--post-success-home-frames", type=int, default=15)
    ap.add_argument("--post-success-step-sec", type=float, default=0.10)
    ap.add_argument("--post-success-return-home", dest="post_success_return_home", action="store_true", default=True)
    ap.add_argument("--no-post-success-return-home", dest="post_success_return_home", action="store_false")
    ap.add_argument("--action-trace-path", default="outputs/latest_policy_actions.jsonl")
    ap.add_argument("--frame-align-rotation-mode", default="identity", choices=["identity", "start_pose"])
    ap.add_argument("--require-startup-alignment", dest="require_startup_alignment", action="store_true", default=False)
    ap.add_argument("--no-require-startup-alignment", dest="require_startup_alignment", action="store_false")
    ap.add_argument("--startup-pos-tol-m", type=float, default=0.02)
    ap.add_argument("--startup-rot-tol-rad", type=float, default=0.12)

    ap.add_argument("--collector-warmup-steps", type=int, default=1)
    ap.add_argument("--collector-warmup-gripper-cmd", type=float, default=-1.0)
    ap.add_argument("--collector-layout-rand", default="true")
    ap.add_argument(
        "--collector-layout-source",
        default="auto",
        choices=["auto", "none", "seed", "real"],
        help=(
            "Initial LIBERO layout source. "
            "'seed' uses the existing seeded collector randomization, "
            "'real' injects the ArUCo digital twin snapshot from the in-code twin settings, "
            "'none' leaves the default LIBERO reset layout unchanged, "
            "'auto' preserves the legacy behavior from --collector-layout-rand."
        ),
    )
    ap.add_argument(
        "--layout-snapshot-json",
        default=None,
        help=(
            "Validated digital-twin layout JSON to inject when --collector-layout-source=real. "
            "If omitted, the runner captures a fresh camera snapshot itself."
        ),
    )
    ap.add_argument("--collector-layout-randomization-mode", choices=["uniform", "scenario"], default="uniform")
    ap.add_argument("--collector-layout-uniform-max-candidates", type=int, default=5000)
    ap.add_argument("--collector-layout-curriculum-mode", choices=["none", "cubes_sweep"], default="none")
    ap.add_argument("--collector-layout-red-bin-x", type=float, default=-0.20)
    ap.add_argument("--collector-layout-red-bin-y", type=float, default=-0.04)
    ap.add_argument("--collector-layout-green-bin-x", type=float, default=0.00)
    ap.add_argument("--collector-layout-green-bin-y", type=float, default=-0.04)
    ap.add_argument("--collector-layout-grid-x", type=int, default=14)
    ap.add_argument("--collector-layout-grid-y", type=int, default=10)
    ap.add_argument("--collector-layout-jitter", type=float, default=0.004)
    ap.add_argument("--collector-layout-phase-stride", type=int, default=1)
    ap.add_argument("--collector-layout-cube-stride", type=int, default=19)
    ap.add_argument("--collector-layout-phase-tries", type=int, default=96)
    ap.add_argument("--collector-layout-bin-x-min", type=float, default=None)
    ap.add_argument("--collector-layout-bin-x-max", type=float, default=None)
    ap.add_argument("--collector-layout-bin-y-min", type=float, default=None)
    ap.add_argument("--collector-layout-bin-y-max", type=float, default=None)
    ap.add_argument("--collector-layout-cube-x-min", type=float, default=None)
    ap.add_argument("--collector-layout-cube-x-max", type=float, default=None)
    ap.add_argument("--collector-layout-cube-y-min", type=float, default=None)
    ap.add_argument("--collector-layout-cube-y-max", type=float, default=None)
    ap.add_argument("--collector-layout-min-bin-dist", type=float, default=0.18)
    ap.add_argument("--collector-layout-min-cube-dist", type=float, default=0.095)
    ap.add_argument("--collector-layout-min-cube-bin-dist", type=float, default=0.12)
    ap.add_argument(
        "--episode-trigger",
        choices=["none", "enter"],
        default="none",
        help="For multi-episode runs, optionally wait for Enter between episodes so you can rearrange the real table.",
    )

    ap.add_argument("--fix-output-permissions", dest="fix_output_permissions", action="store_true", default=True)
    ap.add_argument("--no-fix-output-permissions", dest="fix_output_permissions", action="store_false")

    ap.add_argument(
        "--export-prog",
        dest="export_prog",
        action="store_true",
        default=True,
        help="After each episode, export the JSONL action trace to a ur5_curobo_control .prog file (overwrites).",
    )
    ap.add_argument("--no-export-prog", dest="export_prog", action="store_false")
    ap.add_argument(
        "--export-prog-path",
        default="/workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog",
        help="Output .prog path. Overwritten on each export. Falls back to <repo>/ros2_ws/... if /workspace is unavailable.",
    )
    ap.add_argument(
        "--export-prog-step-time",
        type=float,
        default=0.1,
        help="Seconds per jointdelta step for the exported .prog (default 0.1 = 10 Hz replay).",
    )
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args(_normalize_cli_tokens(sys.argv[1:]))
    os.environ["ROS_DOMAIN_ID"] = str(int(args.ros_domain_id))
    if args.n_envs != 1:
        raise ValueError("This bridge controls a single UR5; use --n-envs 1.")
    if args.robot is None and str(args.libero_suite).lower().startswith("libero_ur5"):
        args.robot = "UR5e"
    if (args.policy_path is None) and (args.replay_actions_jsonl is None):
        raise ValueError("Pass --policy-path for inference or --replay-actions-jsonl for replay.")

    # Keep policy rollouts reproducible for a fixed --seed, matching the pure LIBERO runner.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    run_dir = _make_run_dir(outdir, args.run_name)
    _setup_logging(run_dir / "runner.log")

    logging.info("Starting SmolVLA LIBERO -> UR5 Gazebo trajectory runner")
    logging.info("Run dir: %s", run_dir)
    logging.info("Runner ROS_DOMAIN_ID=%s", os.environ.get("ROS_DOMAIN_ID", ""))
    logging.info("Args: %s", _jsonable(vars(args)))

    envs = None
    bridge = None
    executor_thread = None
    gazebo_proc = None
    gazebo_log_fh = None
    gazebo_launched_by_runner = False
    try:
        device = get_safe_torch_device(args.device, log=True)
        action_trace_path = Path(args.action_trace_path)
        if not action_trace_path.is_absolute():
            action_trace_path = Path.cwd() / action_trace_path

        if args.replay_actions_jsonl is not None:
            replay_path = Path(args.replay_actions_jsonl).expanduser().resolve()
            layout_snapshot = _resolve_replay_layout_snapshot(args, replay_path)
            generated_world_path = _write_gazebo_world(run_dir, layout_snapshot)
            gazebo_proc, gazebo_log_fh, gazebo_launched_by_runner = _launch_gazebo_if_needed(
                args,
                run_dir,
                world_path=generated_world_path,
            )
            rclpy.init()
            bridge = UR5GazeboActionBridge(
                joint_state_topic=args.joint_state_topic,
                trajectory_topic=args.trajectory_topic,
                trajectory_command_mode=args.trajectory_command_mode,
                ur5_joint_names=[x.strip() for x in str(args.ur5_joint_names).split(",") if x.strip()],
                gripper_joint_names=[x.strip() for x in str(args.gripper_joint_names).split(",") if x.strip()],
                ee_frame=args.ee_frame,
                ur5_xacro_path=args.ur5_xacro_path,
                trajectory_time_sec=args.trajectory_time_sec,
                gripper_open=args.gripper_open,
                gripper_closed=args.gripper_closed,
                gripper_threshold=args.gripper_threshold,
                gripper_max_effort=args.gripper_max_effort,
                gripper_hysteresis=args.gripper_hysteresis,
                gripper_max_delta_per_step=args.gripper_max_delta_per_step,
                workspace_x_min=args.workspace_x_min,
                workspace_x_max=args.workspace_x_max,
                workspace_y_min=args.workspace_y_min,
                workspace_y_max=args.workspace_y_max,
                workspace_z_min=args.workspace_z_min,
                workspace_z_max=args.workspace_z_max,
                gazebo_overhead_topic=args.gazebo_overhead_topic if args.record_gazebo_video or args.record_comparison_video else None,
                gazebo_wrist_topic=args.gazebo_wrist_topic if args.record_gazebo_video or args.record_comparison_video else None,
            )
            executor_thread = _ExecutorThread(bridge)
            executor_thread.start()
            traj_interface = bridge.wait_for_trajectory_interface(timeout_sec=args.ros_ready_timeout)
            logging.info("Trajectory interface ready: %s", traj_interface)
            _ensure_gzclient(args, run_dir, log_fh=gazebo_log_fh)
            replay_summary = run_action_replay(
                args=args,
                bridge=bridge,
                run_dir=run_dir,
                replay_path=replay_path,
                layout_snapshot=layout_snapshot,
            )
            summary = {"mode": "replay", **replay_summary}
            meta = {
                "args": vars(args),
                "run_dir": str(run_dir),
                "mode": "replay",
                "generated_world_path": str(generated_world_path),
                "layout_snapshot": _jsonable(layout_snapshot),
                "summary": summary,
                "gazebo": {
                    "auto_launch_gazebo": bool(args.auto_launch_gazebo),
                    "restart_gazebo": bool(args.restart_gazebo),
                    "gazebo_gui": str(args.gazebo_gui),
                    "gazebo_headless": str(args.gazebo_headless),
                    "gazebo_warmup_sec": float(args.gazebo_warmup_sec),
                    "gazebo_launched_by_runner": bool(gazebo_launched_by_runner),
                    "shutdown_launched_gazebo": bool(args.shutdown_launched_gazebo),
                },
            }
            _record_run_meta(run_dir, meta)
            logging.info("Summary: %s", summary)
            logging.info("Completed replay run.")
            return

        collector_layout_helper = _make_collector_layout_helper(args)
        seed_sequence = _resolve_episode_seeds(args)
        (
            envs,
            env,
            task_used,
            model_dir,
            repo_cfg,
            env_cfg,
            policy_cfg,
            policy,
            preprocessor,
            postprocessor,
            env_preprocessor,
            env_postprocessor,
        ) = _build_policy_and_env(args, device)
        layout_source = _resolve_collector_layout_source(args)
        real_layout_previous_xy: dict[str, np.ndarray] | None = None
        initial_obs, layout_snapshot, real_layout_previous_xy = _prepare_initial_observation(
            args=args,
            env=env,
            collector_layout_helper=collector_layout_helper,
            episode_seed=int(seed_sequence[0]),
            previous_xy=None if layout_source == "real" else real_layout_previous_xy,
        )
        if layout_source == "real":
            real_layout_previous_xy = None
        generated_world_path = _write_gazebo_world(run_dir, layout_snapshot)
        gazebo_proc, gazebo_log_fh, gazebo_launched_by_runner = _launch_gazebo_if_needed(
            args,
            run_dir,
            world_path=generated_world_path,
        )
        rclpy.init()
        bridge = UR5GazeboActionBridge(
            joint_state_topic=args.joint_state_topic,
            trajectory_topic=args.trajectory_topic,
            trajectory_command_mode=args.trajectory_command_mode,
            ur5_joint_names=[x.strip() for x in str(args.ur5_joint_names).split(",") if x.strip()],
            gripper_joint_names=[x.strip() for x in str(args.gripper_joint_names).split(",") if x.strip()],
            ee_frame=args.ee_frame,
            ur5_xacro_path=args.ur5_xacro_path,
            trajectory_time_sec=args.trajectory_time_sec,
            gripper_open=args.gripper_open,
            gripper_closed=args.gripper_closed,
            gripper_threshold=args.gripper_threshold,
            gripper_max_effort=args.gripper_max_effort,
            gripper_hysteresis=args.gripper_hysteresis,
            gripper_max_delta_per_step=args.gripper_max_delta_per_step,
            workspace_x_min=args.workspace_x_min,
            workspace_x_max=args.workspace_x_max,
            workspace_y_min=args.workspace_y_min,
            workspace_y_max=args.workspace_y_max,
            workspace_z_min=args.workspace_z_min,
            workspace_z_max=args.workspace_z_max,
            gazebo_overhead_topic=args.gazebo_overhead_topic if args.record_gazebo_video or args.record_comparison_video else None,
            gazebo_wrist_topic=args.gazebo_wrist_topic if args.record_gazebo_video or args.record_comparison_video else None,
        )
        executor_thread = _ExecutorThread(bridge)
        executor_thread.start()
        traj_interface = bridge.wait_for_trajectory_interface(timeout_sec=args.ros_ready_timeout)
        logging.info("Trajectory interface ready: %s", traj_interface)
        _ensure_gzclient(args, run_dir, log_fh=gazebo_log_fh)
        _apply_layout_snapshot_to_gazebo_scene(bridge, layout_snapshot)

        if args.record_gazebo_video or args.record_comparison_video:
            try:
                frame_key = "overhead" if str(args.video_camera) == "agentview_image" else "wrist"
                _, _ = bridge.wait_for_latest_rgb(frame_key, timeout_sec=3.0, fresh_after_ns=None, allow_stale=False)
                logging.info("Gazebo camera stream is live for key=%s.", frame_key)
            except Exception as exc:
                logging.warning("Failed to confirm live Gazebo camera stream before rollout: %s", exc)

        meta = {
            "args": vars(args),
            "run_dir": str(run_dir),
            "model_dir": str(model_dir),
            "seed_sequence": seed_sequence,
            "persistent_episode_loop": bool(_episode_loop_is_persistent(args)),
            "env_cfg": _jsonable(env_cfg),
            "policy_cfg": _jsonable(policy_cfg),
            "repo_config_json": repo_cfg,
            "task_used": task_used[0],
            "generated_world_path": str(generated_world_path),
            "layout_snapshot": _jsonable(layout_snapshot),
            "gazebo": {
                "auto_launch_gazebo": bool(args.auto_launch_gazebo),
                "restart_gazebo": bool(args.restart_gazebo),
                "gazebo_gui": str(args.gazebo_gui),
                "gazebo_headless": str(args.gazebo_headless),
                "gazebo_warmup_sec": float(args.gazebo_warmup_sec),
                "gazebo_launched_by_runner": bool(gazebo_launched_by_runner),
                "shutdown_launched_gazebo": bool(args.shutdown_launched_gazebo),
            },
            "trajectory_contract": {
                "action_layout": "[dx, dy, dz, droll, dpitch, dyaw, gripper]",
                "pos_scale": float(args.pos_scale),
                "rot_scale": float(args.rot_scale),
                "delta_reference": str(args.delta_reference),
                "frame_align_rotation_mode": str(args.frame_align_rotation_mode),
                "startup_joints": _parse_joint_values(args.startup_joints, expected=len(UR5_DEFAULT_JOINTS)),
                "startup_pos_tol_m": float(args.startup_pos_tol_m),
                "startup_rot_tol_rad": float(args.startup_rot_tol_rad),
                "require_startup_alignment": bool(args.require_startup_alignment),
                "workspace_bounds": {
                    "x": [float(args.workspace_x_min), float(args.workspace_x_max)],
                    "y": [float(args.workspace_y_min), float(args.workspace_y_max)],
                    "z": [float(args.workspace_z_min), float(args.workspace_z_max)],
                },
                "trajectory_command_mode": str(args.trajectory_command_mode),
            },
        }
        _record_run_meta(run_dir, meta)

        episode_results: list[dict[str, Any]] = []
        batch_mode = bool(_episode_loop_is_persistent(args) or len(seed_sequence) > 1)
        persistent_loop = bool(_episode_loop_is_persistent(args))
        episodes_jsonl_path = run_dir / "episodes.jsonl"
        episode_idx = 0
        try:
            while True:
                if (not persistent_loop) and episode_idx >= len(seed_sequence):
                    break
                episode_idx += 1
                episode_seed = _episode_seed_at_index(args, layout_source, seed_sequence, episode_idx - 1)
                total_episodes_text = "..." if persistent_loop else str(len(seed_sequence))
                if episode_idx == 1:
                    episode_obs = initial_obs
                    episode_layout_snapshot = layout_snapshot
                else:
                    if str(args.episode_trigger) == "enter":
                        input(
                            f"Episode {episode_idx}/{total_episodes_text} ready. "
                            "Arrange the next layout, then press Enter to continue..."
                        )
                    episode_obs, episode_layout_snapshot, real_layout_previous_xy = _prepare_initial_observation(
                        args=args,
                        env=env,
                        collector_layout_helper=collector_layout_helper,
                        episode_seed=int(episode_seed),
                        previous_xy=None if layout_source == "real" else real_layout_previous_xy,
                    )
                    if layout_source == "real":
                        real_layout_previous_xy = None
                    _apply_layout_snapshot_to_gazebo_scene(bridge, episode_layout_snapshot)

                episode_dir = run_dir if not batch_mode else (run_dir / f"episode_{episode_idx:03d}_seed_{episode_seed}")
                if batch_mode:
                    episode_dir.mkdir(parents=True, exist_ok=True)
                episode_action_trace_path = action_trace_path
                logging.info(
                    "Starting Gazebo episode %d/%s with seed=%s%s",
                    episode_idx,
                    total_episodes_text,
                    episode_seed,
                    " (checkpoint already loaded)" if batch_mode else "",
                )
                summary = run_policy_rollout(
                    args=args,
                    env=env,
                    policy=policy,
                    env_preprocessor=env_preprocessor,
                    env_postprocessor=env_postprocessor,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    bridge=bridge,
                    task_used=task_used,
                    use_amp=args.amp,
                    device=device,
                    run_dir=episode_dir,
                    action_trace_path=episode_action_trace_path,
                    initial_obs=episode_obs,
                    layout_snapshot=episode_layout_snapshot,
                    episode_seed=int(episode_seed),
                )
                snapshot_action_trace_path, snapshot_action_trace_meta_path = _snapshot_latest_action_trace(
                    action_trace_path,
                    episode_dir if batch_mode else None,
                )
                episode_summary = {
                    **summary,
                    "episode_index": int(episode_idx),
                    "seed": int(episode_seed),
                    "layout_snapshot": _jsonable(episode_layout_snapshot),
                    "action_trace_path": (
                        str(snapshot_action_trace_path)
                        if snapshot_action_trace_path is not None
                        else str(action_trace_path)
                    ),
                    "latest_action_trace_path": str(action_trace_path),
                    "action_trace_meta_path": (
                        str(snapshot_action_trace_meta_path)
                        if snapshot_action_trace_meta_path is not None
                        else str(action_trace_path.with_suffix(".meta.json"))
                    ),
                }
                episode_results.append(episode_summary)
                _append_jsonl(episodes_jsonl_path, episode_summary)
                if batch_mode:
                    (episode_dir / "result.json").write_text(
                        json.dumps(episode_summary, indent=2, default=_jsonable),
                        encoding="utf-8",
                    )
                logging.info("Episode summary: %s", episode_summary)

                if bool(getattr(args, "export_prog", False)):
                    export_target = _resolve_export_prog_path(str(args.export_prog_path))
                    _export_actions_to_prog(
                        actions_jsonl=action_trace_path,
                        output_prog=export_target,
                        step_time=float(args.export_prog_step_time),
                    )
        except KeyboardInterrupt:
            logging.info("Gazebo episode loop interrupted by user. Writing partial results.")

        if batch_mode and episode_results:
            (run_dir / "batch_results.json").write_text(
                json.dumps({"episodes": episode_results}, indent=2, default=_jsonable),
                encoding="utf-8",
            )
        logging.info("Meta: %s", run_dir / "run_meta.json")
        logging.info("Completed.")
    finally:
        if envs is not None:
            try:
                close_envs(envs)
            except Exception as exc:
                logging.warning(f"Failed to close envs cleanly: {exc}")
        if executor_thread is not None:
            try:
                executor_thread.shutdown()
            except Exception:
                pass
        if bridge is not None:
            try:
                bridge.destroy_node()
            except Exception:
                pass
        if rclpy.ok():
            rclpy.shutdown()
        if gazebo_proc is not None:
            try:
                if gazebo_launched_by_runner and args.shutdown_launched_gazebo and gazebo_proc.poll() is None:
                    gazebo_proc.terminate()
                    try:
                        gazebo_proc.wait(timeout=8.0)
                    except Exception:
                        gazebo_proc.kill()
                elif gazebo_proc.poll() is None:
                    logging.info("Gazebo process was launched by this runner and left alive (--keep-launched-gazebo).")
            except Exception as exc:
                logging.warning(f"Failed to clean up Gazebo process: {exc}")
        if gazebo_log_fh is not None:
            try:
                gazebo_log_fh.close()
            except Exception:
                pass
        if args.fix_output_permissions:
            try:
                uid, gid = _infer_workspace_owner_uid_gid()
                _fix_tree_permissions(run_dir, uid, gid)
                _fix_tree_permissions(outdir, uid, gid)
                owner_msg = f"{uid}:{gid}" if (uid is not None and gid is not None) else "unchanged(owner unknown)"
                logging.info(f"Output permissions normalized for {run_dir} (owner={owner_msg}).")
            except Exception as exc:
                logging.warning(f"Failed to normalize output permissions for {run_dir}: {exc}")


if __name__ == "__main__":
    main()
