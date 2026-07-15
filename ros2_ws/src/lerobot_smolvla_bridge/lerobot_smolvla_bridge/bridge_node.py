#!/usr/bin/env python3
from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy

import sys

# Ensure ros2-run shells see venv + cmeel modules (pinocchio lives under cmeel.prefix).
_EXTRA_PYTHON_PATHS = [
    "/opt/venv/lib/python3.10/site-packages",
    "/opt/venv/lib/python3.10/site-packages/cmeel.prefix/lib/python3.10/site-packages",
    "/workspace/lerobot/src",
]
for _path in _EXTRA_PYTHON_PATHS:
    if _path not in sys.path and os.path.isdir(_path):
        sys.path.insert(0, _path)

import torch  # type: ignore

try:
    import lerobot  # type: ignore
except ModuleNotFoundError:
    for extra_path in _EXTRA_PYTHON_PATHS:
        if extra_path not in sys.path and os.path.isdir(extra_path):
            sys.path.insert(0, extra_path)
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import GripperCommand
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from tf2_ros import Buffer, TransformListener

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.envs.configs import EnvConfig
from lerobot.policies.factory import make_policy, make_policy_config, make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.scripts.lerobot_run_smolvla import (
    _coerce_feature_maps,
    _load_repo_config_json,
    _patch_cfg_from_repo_json,
    _safe_setattr,
    resolve_model_dir,
)
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from lerobot.utils.utils import get_safe_torch_device

try:
    import pinocchio as pin
except Exception as exc:  # pragma: no cover - optional dependency
    pin = None
    _PIN_IMPORT_ERROR = exc


@dataclass
class BridgeState:
    overhead_image: Optional[np.ndarray] = None
    wrist_image: Optional[np.ndarray] = None
    image_stamp: Optional[Time] = None
    joint_state: Optional[JointState] = None


@dataclass
class BridgeEnvConfig(EnvConfig):
    image_height: int = 256
    image_width: int = 256
    state_dim: int = 8

    def __post_init__(self) -> None:
        self.features = {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
            "image": PolicyFeature(
                type=FeatureType.VISUAL, shape=(self.image_height, self.image_width, 3)
            ),
            "image2": PolicyFeature(
                type=FeatureType.VISUAL, shape=(self.image_height, self.image_width, 3)
            ),
            "state": PolicyFeature(type=FeatureType.STATE, shape=(self.state_dim,)),
        }
        self.features_map = {
            ACTION: ACTION,
            "image": f"{OBS_IMAGES}.image",
            "image2": f"{OBS_IMAGES}.image2",
            "state": OBS_STATE,
        }

    @property
    def gym_kwargs(self) -> dict:
        return {}


class SmolVLARosBridge(Node):
    def __init__(self) -> None:
        super().__init__("smolvla_bridge")

        # Parameters
        self.declare_parameter("policy_path", "HuggingFaceVLA/smolvla_libero")
        self.declare_parameter("device", "cuda")
        self.declare_parameter("use_amp", True)
        self.declare_parameter("task_text", "put the red cube in the bin")

        self.declare_parameter("image_topic_overhead", "/agentview_image/image_raw")
        self.declare_parameter("image_topic_wrist", "/robot0_eye_in_hand_image/image_raw")
        self.declare_parameter("joint_state_topic", "/joint_states")

        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("ee_frame", "tool0")

        self.declare_parameter(
            "ur5_joint_names",
            [
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            ],
        )
        self.declare_parameter(
            "gripper_joint_names",
            ["robotiq_85_left_knuckle_joint", "robotiq_85_right_knuckle_joint"],
        )

        self.declare_parameter("pos_scale", 0.005)
        self.declare_parameter("rot_scale", 0.05)
        self.declare_parameter("ik_damping", 0.01)
        self.declare_parameter("ik_max_iters", 50)
        self.declare_parameter("ik_tol", 1e-4)

        self.declare_parameter("gripper_open", 0.80285)
        self.declare_parameter("gripper_closed", -0.05)

        self.declare_parameter("control_rate_hz", 10.0)
        self.declare_parameter("workspace_x_min", 0.20)
        self.declare_parameter("workspace_x_max", 1.05)
        self.declare_parameter("workspace_y_min", -0.50)
        self.declare_parameter("workspace_y_max", 0.50)
        self.declare_parameter("workspace_z_min", 0.75)
        self.declare_parameter("workspace_z_max", 1.30)

        self.state = BridgeState()
        self.state_lock = threading.Lock()
        self.cv_bridge = CvBridge()
        self._last_workspace_clip_log_s = 0.0

        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Joint state subscriber
        joint_state_topic = self.get_parameter("joint_state_topic").get_parameter_value().string_value
        self.joint_state_sub = self.create_subscription(JointState, joint_state_topic, self._joint_cb, 10)

        # Image subscribers (approx sync)
        overhead_topic = self.get_parameter("image_topic_overhead").get_parameter_value().string_value
        wrist_topic = self.get_parameter("image_topic_wrist").get_parameter_value().string_value
        self.get_logger().info(f"Subscribing to cameras: {overhead_topic}, {wrist_topic}")

        self.overhead_sub = Subscriber(self, Image, overhead_topic)
        self.wrist_sub = Subscriber(self, Image, wrist_topic)
        self.ts = ApproximateTimeSynchronizer([self.overhead_sub, self.wrist_sub], queue_size=5, slop=0.1)
        self.ts.registerCallback(self._image_cb)

        # Publishers
        self.traj_pub = self.create_publisher(JointTrajectory, "/joint_trajectory_controller/joint_trajectory", 10)

        self.gripper_left_client = ActionClient(self, GripperCommand, "/robotiq_controller_LKJ/gripper_cmd")
        self.gripper_right_client = ActionClient(self, GripperCommand, "/robotiq_controller_RKJ/gripper_cmd")

        # Policy setup
        self.policy, self.preprocessor, self.postprocessor = self._load_policy()

        # Pinocchio model for IK
        (
            self.pin_model,
            self.pin_data,
            self.ee_frame_id,
            self.pin_joint_name_to_idx,
        ) = self._load_pinocchio_model()

        # Control loop
        control_rate = self.get_parameter("control_rate_hz").get_parameter_value().double_value
        self.timer = self.create_timer(1.0 / control_rate, self._control_tick)

    def _joint_cb(self, msg: JointState) -> None:
        with self.state_lock:
            self.state.joint_state = msg

    def _image_cb(self, overhead_msg: Image, wrist_msg: Image) -> None:
        overhead = self._ros_image_to_rgb(overhead_msg)
        wrist = self._ros_image_to_rgb(wrist_msg)
        with self.state_lock:
            self.state.overhead_image = overhead
            self.state.wrist_image = wrist
            self.state.image_stamp = Time.from_msg(overhead_msg.header.stamp)

    def _ros_image_to_rgb(self, msg: Image) -> np.ndarray:
        cv_img = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        # Convert BGR->RGB and ensure contiguous to avoid negative strides for torch
        rgb = cv_img[:, :, ::-1].copy()
        return rgb

    def _load_policy(self):
        policy_path = self.get_parameter("policy_path").get_parameter_value().string_value
        device_str = self.get_parameter("device").get_parameter_value().string_value
        use_amp = self.get_parameter("use_amp").get_parameter_value().bool_value

        device = get_safe_torch_device(device_str, log=True)
        self._device_type = device.type
        self._use_amp = use_amp
        model_dir = resolve_model_dir(policy_path)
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
        if not isinstance(policy_cfg, SmolVLAConfig):
            raise RuntimeError("Loaded policy config is not SmolVLAConfig")

        env_cfg = BridgeEnvConfig()
        policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map={})
        policy.eval()

        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=model_dir,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )

        if use_amp:
            self.get_logger().info("AMP is enabled for inference")

        return policy, preprocessor, postprocessor

    def _load_pinocchio_model(self):
        global pin
        if pin is None:
            # Try a late import in case PYTHONPATH was updated after module import
            try:
                for path in _EXTRA_PYTHON_PATHS:
                    if path not in sys.path and os.path.isdir(path):
                        sys.path.insert(0, path)
                import importlib

                pin = importlib.import_module("pinocchio")
            except Exception as exc:
                detail = f" ({exc})"
                if "_PIN_IMPORT_ERROR" in globals():
                    detail = f" ({_PIN_IMPORT_ERROR})"
                self.get_logger().warn(f"pinocchio is not available; IK will be disabled{detail}")
                return None, None, None, None

        ur5_pkg = get_package_share_directory("ros2srrc_ur5_gazebo")
        xacro_path = os.path.join(ur5_pkg, "urdf", "ur5_robotiq_2f85_with_cams.urdf.xacro")
        urdf_out = "/tmp/ur5_smolvla.urdf"

        cmd = [
            "xacro",
            xacro_path,
            "bringup:=false",
            "EE:=true",
            "EE_name:=robotiq_2f85",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            Path(urdf_out).write_text(result.stdout)
        except subprocess.CalledProcessError as exc:
            self.get_logger().error(f"Failed to run xacro: {exc.stderr}")
            raise

        model = pin.buildModelFromUrdf(urdf_out)
        data = model.createData()

        ee_frame = self.get_parameter("ee_frame").get_parameter_value().string_value
        try:
            frame_id = model.getFrameId(ee_frame)
        except Exception:
            raise RuntimeError(f"Frame '{ee_frame}' not found in URDF")

        name_to_idx = {model.names[jid]: model.joints[jid].idx_q for jid in range(1, model.njoints)}
        return model, data, frame_id, name_to_idx

    def _control_tick(self) -> None:
        with self.state_lock:
            overhead = self.state.overhead_image
            wrist = self.state.wrist_image
            joint_state = self.state.joint_state

        if overhead is None or wrist is None or joint_state is None:
            return

        obs_state = self._build_observation_state(joint_state)
        if obs_state is None:
            return

        obs = {
            "observation.images.image": torch.from_numpy(overhead)
            .permute(2, 0, 1)
            .contiguous()
            .float()
            .div(255.0),
            "observation.images.image2": torch.from_numpy(wrist)
            .permute(2, 0, 1)
            .contiguous()
            .float()
            .div(255.0),
            "observation.state": torch.from_numpy(obs_state).float(),
            "task": self.get_parameter("task_text").get_parameter_value().string_value,
        }

        with torch.inference_mode():
            autocast_ctx = (
                torch.autocast(device_type=self._device_type, dtype=torch.float16)
                if getattr(self, "_use_amp", False) and self._device_type != "cpu"
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with autocast_ctx:
                proc_in = self.preprocessor(obs)
                action = self.policy.select_action(proc_in)
                action = self.postprocessor(action)

        action_np = action.squeeze(0).cpu().numpy()
        if action_np.shape[0] != 7:
            self.get_logger().warn(f"Unexpected action shape: {action_np.shape}")
            return

        self._apply_action(action_np, joint_state)

    def _build_observation_state(self, joint_state: JointState) -> Optional[np.ndarray]:
        try:
            tf = self._lookup_ee_transform()
        except Exception as exc:
            self.get_logger().warn(f"TF lookup failed: {exc}")
            return None

        pos = np.array([tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z])
        quat = np.array(
            [
                tf.transform.rotation.x,
                tf.transform.rotation.y,
                tf.transform.rotation.z,
                tf.transform.rotation.w,
            ]
        )
        axis_angle = self._quat_to_axis_angle(quat)

        gripper_qpos = self._get_gripper_qpos(joint_state)

        state = np.concatenate([pos, axis_angle, gripper_qpos], axis=0).astype(np.float32)
        return state

    def _lookup_ee_transform(self) -> TransformStamped:
        base_frame = self.get_parameter("base_frame").get_parameter_value().string_value
        ee_frame = self.get_parameter("ee_frame").get_parameter_value().string_value
        return self.tf_buffer.lookup_transform(base_frame, ee_frame, rclpy.time.Time())

    def _get_gripper_qpos(self, joint_state: JointState) -> np.ndarray:
        gripper_joint_names = self.get_parameter("gripper_joint_names").get_parameter_value().string_array_value
        name_to_pos = {name: pos for name, pos in zip(joint_state.name, joint_state.position)}
        values = []
        for name in gripper_joint_names:
            values.append(name_to_pos.get(name, 0.0))
        return np.array(values, dtype=np.float32)

    def _apply_action(self, action: np.ndarray, joint_state: JointState) -> None:
        if self.pin_model is None or self.pin_joint_name_to_idx is None:
            if not hasattr(self, "_pinocchio_warned"):
                self._pinocchio_warned = True
                self.get_logger().warn("Pinocchio not available; skipping arm motion")
        else:
            q = self._extract_joint_positions(joint_state)
            if q is not None:
                q_next = self._solve_ik(q, action)
                if q_next is not None:
                    self._publish_joint_trajectory(q_next)

        self._send_gripper_command(action[6])

    def _extract_joint_positions(self, joint_state: JointState) -> Optional[np.ndarray]:
        if self.pin_model is None or self.pin_joint_name_to_idx is None:
            return None

        ur5_joint_names = self.get_parameter("ur5_joint_names").get_parameter_value().string_array_value
        name_to_pos = {name: pos for name, pos in zip(joint_state.name, joint_state.position)}
        q = pin.neutral(self.pin_model)
        for name in ur5_joint_names:
            if name not in name_to_pos:
                self.get_logger().warn(f"Joint '{name}' missing in /joint_states")
                return None
            if name not in self.pin_joint_name_to_idx:
                self.get_logger().warn(f"Joint '{name}' not found in Pinocchio model")
                return None
            q[self.pin_joint_name_to_idx[name]] = name_to_pos[name]
        return np.array(q, dtype=np.float64)

    def _solve_ik(self, q: np.ndarray, action: np.ndarray) -> Optional[np.ndarray]:
        pos_scale = self.get_parameter("pos_scale").get_parameter_value().double_value
        rot_scale = self.get_parameter("rot_scale").get_parameter_value().double_value
        damping = self.get_parameter("ik_damping").get_parameter_value().double_value
        max_iters = self.get_parameter("ik_max_iters").get_parameter_value().integer_value
        tol = self.get_parameter("ik_tol").get_parameter_value().double_value

        delta_pos = action[0:3] * pos_scale
        delta_rot = action[3:6] * rot_scale

        # Build target pose
        pin.forwardKinematics(self.pin_model, self.pin_data, q)
        pin.updateFramePlacements(self.pin_model, self.pin_data)
        current = self.pin_data.oMf[self.ee_frame_id]

        target_translation = current.translation + delta_pos
        target_translation = self._clip_target_translation(target_translation)
        target_rotation = current.rotation @ pin.exp3(delta_rot)
        target = pin.SE3(target_rotation, target_translation)

        q_sol = q.copy()
        for _ in range(max_iters):
            pin.forwardKinematics(self.pin_model, self.pin_data, q_sol)
            pin.updateFramePlacements(self.pin_model, self.pin_data)
            current = self.pin_data.oMf[self.ee_frame_id]

            error = pin.log6(current.inverse() * target).vector
            if np.linalg.norm(error) < tol:
                break

            jac = pin.computeFrameJacobian(
                self.pin_model,
                self.pin_data,
                q_sol,
                self.ee_frame_id,
                pin.ReferenceFrame.LOCAL,
            )

            jj_t = jac @ jac.T + (damping**2) * np.eye(6)
            dq = jac.T @ np.linalg.solve(jj_t, error)
            # dq is in velocity space (nv); integrate to update configuration (nq)
            q_sol = pin.integrate(self.pin_model, q_sol, dq)
            lower = self.pin_model.lowerPositionLimit
            upper = self.pin_model.upperPositionLimit
            finite = np.isfinite(lower) & np.isfinite(upper)
            q_sol[finite] = np.clip(q_sol[finite], lower[finite], upper[finite])

        return q_sol

    def _clip_target_translation(self, target: np.ndarray) -> np.ndarray:
        x_min = self.get_parameter("workspace_x_min").get_parameter_value().double_value
        x_max = self.get_parameter("workspace_x_max").get_parameter_value().double_value
        y_min = self.get_parameter("workspace_y_min").get_parameter_value().double_value
        y_max = self.get_parameter("workspace_y_max").get_parameter_value().double_value
        z_min = self.get_parameter("workspace_z_min").get_parameter_value().double_value
        z_max = self.get_parameter("workspace_z_max").get_parameter_value().double_value

        clipped = np.array(
            [
                np.clip(target[0], x_min, x_max),
                np.clip(target[1], y_min, y_max),
                np.clip(target[2], z_min, z_max),
            ],
            dtype=np.float64,
        )
        if not np.allclose(clipped, target):
            now_s = time.monotonic()
            if now_s - self._last_workspace_clip_log_s > 2.0:
                self._last_workspace_clip_log_s = now_s
                self.get_logger().warn(
                    "Clipped target pose to workspace bounds: "
                    f"raw={target.tolist()} clipped={clipped.tolist()}"
                )
        return clipped

    def _publish_joint_trajectory(self, q_target: np.ndarray) -> None:
        joint_names = self.get_parameter("ur5_joint_names").get_parameter_value().string_array_value
        if self.pin_joint_name_to_idx is None:
            return

        positions = []
        for name in joint_names:
            idx = self.pin_joint_name_to_idx.get(name)
            if idx is None:
                self.get_logger().warn(f"Joint '{name}' missing in Pinocchio model")
                return
            positions.append(float(q_target[idx]))
        msg = JointTrajectory()
        msg.joint_names = list(joint_names)

        point = JointTrajectoryPoint()
        point.positions = positions
        point.time_from_start.sec = 0
        point.time_from_start.nanosec = int(0.5 * 1e9)
        msg.points.append(point)

        self.traj_pub.publish(msg)

    def _send_gripper_command(self, action_value: float) -> None:
        open_pos = self.get_parameter("gripper_open").get_parameter_value().double_value
        closed_pos = self.get_parameter("gripper_closed").get_parameter_value().double_value

        target = open_pos if action_value < 0.0 else closed_pos
        for client in (self.gripper_left_client, self.gripper_right_client):
            if not client.wait_for_server(timeout_sec=0.0):
                continue
            goal = GripperCommand.Goal()
            goal.command.position = float(target)
            goal.command.max_effort = 50.0
            client.send_goal_async(goal)

    def _quat_to_axis_angle(self, quat: np.ndarray) -> np.ndarray:
        # quat: [x, y, z, w]
        x, y, z, w = quat
        if w > 1.0:
            norm = np.linalg.norm(quat)
            x, y, z, w = quat / norm
        angle = 2.0 * math.acos(w)
        s = math.sqrt(1.0 - w * w)
        if s < 1e-6:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        axis = np.array([x / s, y / s, z / s], dtype=np.float32)
        return axis * angle


def main() -> None:
    rclpy.init()
    node = SmolVLARosBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        # Timeout / external stop can invalidate context before spin returns.
        if "context is not valid" not in str(exc):
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
