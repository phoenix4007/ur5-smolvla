#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance
from controller_manager_msgs.srv import (
    ConfigureController,
    ListControllers,
    ListHardwareComponents,
    LoadController,
    SwitchController,
)
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

try:
    from robotiq_2f_urcap_adapter.action import GripperCommand as RobotiqGripperCommand
except Exception:
    RobotiqGripperCommand = None


UR5_JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

COMMON_TRAJECTORY_CONTROLLERS = [
    "scaled_joint_trajectory_controller",
    "joint_trajectory_controller",
    "passthrough_trajectory_controller",
]

LIBERO_GRIPPER_QPOS_OPEN = np.array([-0.0273, -0.2620], dtype=np.float64)
LIBERO_GRIPPER_QPOS_CLOSED = np.array([0.4003, -0.5129], dtype=np.float64)
GAZEBO_HARDWARE_HINTS = ("gazebo", "gazebo_ros2_control", "gazebosystem")


@dataclass
class ReplayRow:
    step: int
    target_joint_values: np.ndarray
    gripper_action: float
    libero_next_gripper_qpos: Optional[np.ndarray]


def _duration_from_seconds(seconds: float) -> Duration:
    seconds = max(0.0, float(seconds))
    whole_seconds = int(seconds)
    nanoseconds = int(round((seconds - whole_seconds) * 1e9))
    if nanoseconds >= 1_000_000_000:
        whole_seconds += 1
        nanoseconds -= 1_000_000_000
    return Duration(sec=whole_seconds, nanosec=nanoseconds)


def _status_to_str(status: int) -> str:
    return {
        GoalStatus.STATUS_UNKNOWN: "UNKNOWN",
        GoalStatus.STATUS_ACCEPTED: "ACCEPTED",
        GoalStatus.STATUS_EXECUTING: "EXECUTING",
        GoalStatus.STATUS_CANCELING: "CANCELING",
        GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED",
        GoalStatus.STATUS_CANCELED: "CANCELED",
        GoalStatus.STATUS_ABORTED: "ABORTED",
    }.get(int(status), f"UNKNOWN_{status}")


def _fjt_error_to_str(error_code: int) -> str:
    return {
        FollowJointTrajectory.Result.SUCCESSFUL: "SUCCESSFUL",
        FollowJointTrajectory.Result.INVALID_GOAL: "INVALID_GOAL",
        FollowJointTrajectory.Result.INVALID_JOINTS: "INVALID_JOINTS",
        FollowJointTrajectory.Result.OLD_HEADER_TIMESTAMP: "OLD_HEADER_TIMESTAMP",
        FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED: "PATH_TOLERANCE_VIOLATED",
        FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED: "GOAL_TOLERANCE_VIOLATED",
    }.get(int(error_code), f"UNKNOWN_{error_code}")


def _normalized_gripper_closure_from_libero_qpos(gripper_qpos: np.ndarray) -> float:
    q = np.asarray(gripper_qpos, dtype=np.float64).reshape(-1)[:2]
    alphas: list[float] = []
    for cur, q_open, q_closed in zip(q, LIBERO_GRIPPER_QPOS_OPEN, LIBERO_GRIPPER_QPOS_CLOSED):
        denom = float(q_closed - q_open)
        if abs(denom) < 1e-8:
            continue
        alphas.append((float(cur) - float(q_open)) / denom)
    if not alphas:
        return 0.0
    return float(np.clip(float(np.mean(alphas)), 0.0, 1.0))


def _max_abs_joint_err(current: np.ndarray, target: np.ndarray) -> float:
    current = np.asarray(current, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    return float(np.max(np.abs(current - target)))


def _resolve_expected_hardware_kind(expected_hardware: str, controller_name: str) -> str:
    expected = str(expected_hardware).strip().lower()
    if expected == "auto":
        name = str(controller_name).strip().strip("/")
        return "ur" if name == "scaled_joint_trajectory_controller" else "any"
    return expected


def _hardware_component_to_dict(component: Any) -> dict[str, Any]:
    lifecycle_state = getattr(component, "state", None)
    return {
        "name": str(getattr(component, "name", "")),
        "type": str(getattr(component, "type", "")),
        "class_type": str(getattr(component, "class_type", "")),
        "state_id": int(getattr(lifecycle_state, "id", 0)),
        "state_label": str(getattr(lifecycle_state, "label", "")),
    }


def _is_gazebo_hardware_component(component: Any) -> bool:
    text = " ".join(
        [
            str(getattr(component, "name", "")),
            str(getattr(component, "type", "")),
            str(getattr(component, "class_type", "")),
        ]
    ).lower()
    collapsed = text.replace("_", "").replace("/", "").replace(" ", "")
    return any(hint in text for hint in GAZEBO_HARDWARE_HINTS) or "gazebosystem" in collapsed


def _load_rows(path: Path, *, limit_steps: int) -> list[ReplayRow]:
    rows: list[ReplayRow] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            q_target = row.get("target_joint_values")
            if q_target is None:
                continue
            rows.append(
                ReplayRow(
                    step=int(row["step"]),
                    target_joint_values=np.asarray(q_target, dtype=np.float64).reshape(-1),
                    gripper_action=float(row.get("gripper_action", 0.0)),
                    libero_next_gripper_qpos=(
                        np.asarray(row["libero_next_gripper_qpos"], dtype=np.float64)
                        if row.get("libero_next_gripper_qpos") is not None
                        else None
                    ),
                )
            )
            if limit_steps > 0 and len(rows) >= limit_steps:
                break
    return rows


def _build_replay_windows(rows: list[ReplayRow], *, window_size: int) -> list[list[ReplayRow]]:
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    return [rows[idx : idx + window_size] for idx in range(0, len(rows), window_size)]


class URActionTraceReplayer(Node):
    def __init__(
        self,
        *,
        joint_state_topic: str,
        controller_name: str,
        joint_names: list[str],
        gripper_action_name: str,
        resend_robot_program_service: str,
        dashboard_play_service: str,
        switch_controller_service: str,
    ) -> None:
        super().__init__("ur_action_trace_replayer")
        self._joint_state: Optional[JointState] = None
        self._joint_names = list(joint_names)
        self._joint_state_topic = str(joint_state_topic)
        self._controller_name = str(controller_name).strip().strip("/")
        self._gripper_action_name = str(gripper_action_name).strip()
        self._warned_missing_gripper_server = False

        self.create_subscription(JointState, self._joint_state_topic, self._joint_state_cb, 10)
        self._arm_client = ActionClient(
            self,
            FollowJointTrajectory,
            f"/{self._controller_name}/follow_joint_trajectory",
        )
        self._gripper_client = None
        if RobotiqGripperCommand is not None and self._gripper_action_name:
            self._gripper_client = ActionClient(
                self,
                RobotiqGripperCommand,
                self._gripper_action_name,
            )

        self._resend_robot_program_client = self.create_client(
            Trigger, str(resend_robot_program_service)
        )
        self._dashboard_play_client = self.create_client(Trigger, str(dashboard_play_service))
        self._switch_controller_client = self.create_client(
            SwitchController, str(switch_controller_service)
        )
        self._list_controllers_client = self.create_client(
            ListControllers, "/controller_manager/list_controllers"
        )
        self._load_controller_client = self.create_client(
            LoadController, "/controller_manager/load_controller"
        )
        self._configure_controller_client = self.create_client(
            ConfigureController, "/controller_manager/configure_controller"
        )
        self._list_hardware_components_client = self.create_client(
            ListHardwareComponents, "/controller_manager/list_hardware_components"
        )

    def _joint_state_cb(self, msg: JointState) -> None:
        self._joint_state = msg

    def spin_until(self, predicate, *, timeout_sec: float) -> bool:
        deadline = time.monotonic() + float(timeout_sec)
        while time.monotonic() < deadline:
            if predicate():
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return bool(predicate())

    def _wait_for_service(self, client, *, timeout_sec: float) -> bool:
        return bool(client.wait_for_service(timeout_sec=timeout_sec))

    def _call_trigger(self, client, *, timeout_sec: float) -> dict[str, Any]:
        future = client.call_async(Trigger.Request())
        if not self.spin_until(future.done, timeout_sec=timeout_sec):
            raise TimeoutError(f"Timed out waiting for service {client.srv_name}")
        response = future.result()
        if response is None:
            raise RuntimeError(f"Service call failed for {client.srv_name}")
        return {
            "service": str(client.srv_name),
            "success": bool(response.success),
            "message": str(response.message),
        }

    def _call_service(self, client, request, *, timeout_sec: float):
        future = client.call_async(request)
        if not self.spin_until(future.done, timeout_sec=timeout_sec):
            raise TimeoutError(f"Timed out waiting for service {client.srv_name}")
        response = future.result()
        if response is None:
            raise RuntimeError(f"Service call failed for {client.srv_name}")
        return response

    def list_controllers(self, *, timeout_sec: float) -> list[Any]:
        if not self._wait_for_service(self._list_controllers_client, timeout_sec=timeout_sec):
            return []
        response = self._call_service(
            self._list_controllers_client, ListControllers.Request(), timeout_sec=timeout_sec
        )
        return list(response.controller)

    def list_hardware_components(self, *, timeout_sec: float) -> list[Any]:
        if not self._wait_for_service(self._list_hardware_components_client, timeout_sec=timeout_sec):
            return []
        response = self._call_service(
            self._list_hardware_components_client,
            ListHardwareComponents.Request(),
            timeout_sec=timeout_sec,
        )
        return list(response.component)

    def inspect_controller_manager_hardware(self, *, timeout_sec: float) -> dict[str, Any]:
        result: dict[str, Any] = {
            "service": str(self._list_hardware_components_client.srv_name),
            "service_available": False,
            "components": [],
            "gazebo_components": [],
        }
        if not self._wait_for_service(self._list_hardware_components_client, timeout_sec=timeout_sec):
            return result
        components = self.list_hardware_components(timeout_sec=timeout_sec)
        result["service_available"] = True
        result["components"] = [_hardware_component_to_dict(component) for component in components]
        result["gazebo_components"] = [
            item
            for item, component in zip(result["components"], components)
            if _is_gazebo_hardware_component(component)
        ]
        return result

    def ensure_controller_active(
        self,
        *,
        controller_name: str,
        deactivate_controllers: list[str],
        timeout_sec: float,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "controller_name": str(controller_name),
            "loaded": False,
            "configured": False,
            "switched": False,
            "final_state": None,
            "attempts": [],
        }
        deadline = time.monotonic() + float(timeout_sec)
        while time.monotonic() < deadline:
            remaining = max(0.2, deadline - time.monotonic())
            controllers = self.list_controllers(timeout_sec=min(2.0, remaining))
            controller = next((c for c in controllers if c.name == controller_name), None)

            if controller is None:
                if not self._wait_for_service(self._load_controller_client, timeout_sec=min(2.0, remaining)):
                    result["error"] = "load_controller_service_unavailable"
                    return result
                response = self._call_service(
                    self._load_controller_client,
                    LoadController.Request(name=str(controller_name)),
                    timeout_sec=min(2.0, remaining),
                )
                result["loaded"] = bool(response.ok) or bool(result["loaded"])
                result["attempts"].append(
                    {
                        "operation": "load",
                        "ok": bool(response.ok),
                    }
                )
            else:
                result["type"] = str(controller.type)
                result["final_state"] = str(controller.state)
                if controller.state == "active":
                    return result

                if controller.state == "unconfigured":
                    if not self._wait_for_service(
                        self._configure_controller_client, timeout_sec=min(2.0, remaining)
                    ):
                        result["error"] = "configure_controller_service_unavailable"
                        return result
                    response = self._call_service(
                        self._configure_controller_client,
                        ConfigureController.Request(name=str(controller_name)),
                        timeout_sec=min(2.0, remaining),
                    )
                    result["configured"] = bool(response.ok) or bool(result["configured"])
                    result["attempts"].append(
                        {
                            "operation": "configure",
                            "ok": bool(response.ok),
                            "state_before": str(controller.state),
                        }
                    )

                switch_result = self.maybe_switch_controller(
                    activate_controller=str(controller_name),
                    deactivate_controllers=deactivate_controllers,
                    timeout_sec=min(2.0, remaining),
                )
                result["switched"] = bool(switch_result.get("ok")) or bool(result["switched"])
                result["switch_result"] = switch_result
                result["attempts"].append(
                    {
                        "operation": "switch",
                        "ok": bool(switch_result.get("ok")),
                        "state_before": str(controller.state),
                    }
                )

            self.spin_until(lambda: False, timeout_sec=0.2)

        controllers = self.list_controllers(timeout_sec=1.0)
        controller = next((c for c in controllers if c.name == controller_name), None)
        if controller is not None:
            result["final_state"] = str(controller.state)
            result["type"] = str(controller.type)
        return result

    def maybe_resend_robot_program(self, *, timeout_sec: float) -> dict[str, Any]:
        if not self._wait_for_service(self._resend_robot_program_client, timeout_sec=timeout_sec):
            return {
                "available": False,
                "service": str(self._resend_robot_program_client.srv_name),
                "success": None,
            }
        result = self._call_trigger(self._resend_robot_program_client, timeout_sec=timeout_sec)
        result["available"] = True
        return result

    def maybe_dashboard_play(self, *, timeout_sec: float) -> dict[str, Any]:
        if not self._wait_for_service(self._dashboard_play_client, timeout_sec=timeout_sec):
            return {
                "available": False,
                "service": str(self._dashboard_play_client.srv_name),
                "success": None,
            }
        result = self._call_trigger(self._dashboard_play_client, timeout_sec=timeout_sec)
        result["available"] = True
        return result

    def maybe_switch_controller(
        self,
        *,
        activate_controller: str,
        deactivate_controllers: list[str],
        timeout_sec: float,
    ) -> dict[str, Any]:
        if not self._wait_for_service(self._switch_controller_client, timeout_sec=timeout_sec):
            return {
                "available": False,
                "service": str(self._switch_controller_client.srv_name),
                "ok": None,
            }
        req = SwitchController.Request()
        req.activate_controllers = [str(activate_controller)]
        req.deactivate_controllers = [c for c in deactivate_controllers if c]
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        req.timeout = Duration(sec=int(max(0.0, timeout_sec)), nanosec=0)
        future = self._switch_controller_client.call_async(req)
        if not self.spin_until(future.done, timeout_sec=timeout_sec):
            raise TimeoutError(
                f"Timed out waiting for switch controller service {self._switch_controller_client.srv_name}"
            )
        response = future.result()
        if response is None:
            raise RuntimeError("Controller switch call failed")
        return {
            "available": True,
            "service": str(self._switch_controller_client.srv_name),
            "activate_controller": str(activate_controller),
            "deactivate_controllers": list(req.deactivate_controllers),
            "ok": bool(response.ok),
        }

    def wait_for_joint_state(self, *, timeout_sec: float) -> JointState:
        ok = self.spin_until(lambda: self._joint_state is not None, timeout_sec=timeout_sec)
        if not ok or self._joint_state is None:
            raise TimeoutError(f"Timed out waiting for joint state on {self._joint_state_topic}")
        return self._joint_state

    def current_joint_positions(self) -> np.ndarray:
        msg = self.wait_for_joint_state(timeout_sec=5.0)
        name_to_pos = {name: pos for name, pos in zip(msg.name, msg.position)}
        values: list[float] = []
        for name in self._joint_names:
            if name not in name_to_pos:
                raise KeyError(f"Joint '{name}' is missing from {self._joint_state_topic}")
            values.append(float(name_to_pos[name]))
        return np.asarray(values, dtype=np.float64)

    def wait_until_close(self, *, target: np.ndarray, tol_rad: float, timeout_sec: float) -> tuple[bool, float]:
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        last_err = float("inf")

        def _close_enough() -> bool:
            nonlocal last_err
            current = self.current_joint_positions()
            last_err = float(np.max(np.abs(current - target)))
            return bool(last_err <= float(tol_rad))

        ok = self.spin_until(_close_enough, timeout_sec=timeout_sec)
        return ok, last_err

    def send_arm_goal(
        self,
        *,
        target: np.ndarray,
        trajectory_time_sec: float,
        goal_time_tolerance_sec: float,
        joint_tolerance_rad: float,
        action_timeout_sec: float,
    ) -> dict[str, Any]:
        return self.send_arm_goal_points(
            targets=[target],
            point_spacing_sec=trajectory_time_sec,
            goal_time_tolerance_sec=goal_time_tolerance_sec,
            joint_tolerance_rad=joint_tolerance_rad,
            action_timeout_sec=action_timeout_sec,
        )

    def _build_arm_goal(
        self,
        *,
        targets: list[np.ndarray],
        point_spacing_sec: float,
        goal_time_tolerance_sec: float,
        joint_tolerance_rad: float,
    ) -> FollowJointTrajectory.Goal:
        if not targets:
            raise ValueError("Expected at least one target waypoint")
        if float(point_spacing_sec) <= 0.0:
            raise ValueError(f"point_spacing_sec must be positive, got {point_spacing_sec}")

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = JointTrajectory()
        goal.trajectory.joint_names = list(self._joint_names)

        points: list[JointTrajectoryPoint] = []
        for point_index, target in enumerate(targets, start=1):
            target_arr = np.asarray(target, dtype=np.float64).reshape(-1)
            if target_arr.shape[0] != len(self._joint_names):
                raise ValueError(
                    f"Expected {len(self._joint_names)} arm joints, got {target_arr.shape[0]}"
                )
            point = JointTrajectoryPoint()
            point.positions = [float(x) for x in target_arr.tolist()]
            point.time_from_start = _duration_from_seconds(point_index * float(point_spacing_sec))
            points.append(point)

        goal.trajectory.points = points
        goal.goal_time_tolerance = _duration_from_seconds(goal_time_tolerance_sec)
        goal.goal_tolerance = [
            JointTolerance(name=name, position=float(joint_tolerance_rad), velocity=0.0)
            for name in self._joint_names
        ]
        return goal

    def start_arm_goal_points(
        self,
        *,
        targets: list[np.ndarray],
        point_spacing_sec: float,
        goal_time_tolerance_sec: float,
        joint_tolerance_rad: float,
        action_timeout_sec: float,
    ) -> tuple[Any | None, dict[str, Any] | None]:
        if not self._arm_client.wait_for_server(timeout_sec=action_timeout_sec):
            raise TimeoutError(
                f"Timed out waiting for /{self._controller_name}/follow_joint_trajectory"
            )
        goal = self._build_arm_goal(
            targets=targets,
            point_spacing_sec=point_spacing_sec,
            goal_time_tolerance_sec=goal_time_tolerance_sec,
            joint_tolerance_rad=joint_tolerance_rad,
        )
        send_future = self._arm_client.send_goal_async(goal)
        if not self.spin_until(send_future.done, timeout_sec=action_timeout_sec):
            raise TimeoutError("Timed out waiting for trajectory goal acceptance")
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            return None, {
                "accepted": False,
                "status": "REJECTED",
                "result_error_code": None,
                "result_error_string": "Trajectory goal was rejected",
            }
        return goal_handle, None

    def wait_for_arm_goal_result(
        self,
        *,
        goal_handle: Any,
        action_timeout_sec: float,
    ) -> dict[str, Any]:
        result_future = goal_handle.get_result_async()
        if not self.spin_until(result_future.done, timeout_sec=action_timeout_sec):
            raise TimeoutError("Timed out waiting for trajectory result")
        result_wrap = result_future.result()
        result = result_wrap.result
        return {
            "accepted": True,
            "status": _status_to_str(int(result_wrap.status)),
            "result_error_code": int(result.error_code),
            "result_error_name": _fjt_error_to_str(int(result.error_code)),
            "result_error_string": str(result.error_string),
        }

    def send_arm_goal_points(
        self,
        *,
        targets: list[np.ndarray],
        point_spacing_sec: float,
        goal_time_tolerance_sec: float,
        joint_tolerance_rad: float,
        action_timeout_sec: float,
    ) -> dict[str, Any]:
        goal_handle, rejection = self.start_arm_goal_points(
            targets=targets,
            point_spacing_sec=point_spacing_sec,
            goal_time_tolerance_sec=goal_time_tolerance_sec,
            joint_tolerance_rad=joint_tolerance_rad,
            action_timeout_sec=action_timeout_sec,
        )
        if rejection is not None:
            return rejection
        return self.wait_for_arm_goal_result(
            goal_handle=goal_handle,
            action_timeout_sec=action_timeout_sec,
        )

    def send_gripper_goal(
        self,
        *,
        width_m: float,
        max_effort_n: float,
        max_speed_m_s: float,
        action_timeout_sec: float,
    ) -> dict[str, Any]:
        if self._gripper_client is None:
            return {"sent": False, "reason": "gripper_action_type_unavailable"}
        if not self._gripper_client.wait_for_server(timeout_sec=0.2):
            if not self._warned_missing_gripper_server:
                self.get_logger().warning(
                    f"Robotiq gripper action server is not available at {self._gripper_action_name}; "
                    "gripper replay will be skipped."
                )
                self._warned_missing_gripper_server = True
            return {"sent": False, "reason": "gripper_action_server_unavailable"}

        goal = RobotiqGripperCommand.Goal()
        goal.command.position = float(width_m)
        goal.command.max_effort = float(max_effort_n)
        goal.command.max_speed = float(max_speed_m_s)

        send_future = self._gripper_client.send_goal_async(goal)
        if not self.spin_until(send_future.done, timeout_sec=action_timeout_sec):
            raise TimeoutError("Timed out waiting for gripper goal acceptance")
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            return {"sent": False, "reason": "gripper_goal_rejected"}

        result_future = goal_handle.get_result_async()
        if not self.spin_until(result_future.done, timeout_sec=action_timeout_sec):
            raise TimeoutError("Timed out waiting for gripper result")
        result_wrap = result_future.result()
        result = result_wrap.result
        return {
            "sent": True,
            "status": _status_to_str(int(result_wrap.status)),
            "position": float(result.position),
            "effort": float(result.effort),
            "speed": float(result.speed),
            "stalled": bool(result.stalled),
            "reached_goal": bool(result.reached_goal),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay saved policy action traces to a real UR5 / URSim / fake hardware driver.",
    )
    parser.add_argument(
        "--actions-jsonl",
        default="outputs/gazebo/latest_policy_actions.jsonl",
        help="Path to the saved action trace generated by the Gazebo policy runner.",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/ur5_replay",
        help="Directory where replay logs will be written.",
    )
    parser.add_argument(
        "--limit-steps",
        type=int,
        default=0,
        help="Replay only the first N steps. 0 means replay the whole file.",
    )
    parser.add_argument("--joint-state-topic", default="/joint_states")
    parser.add_argument(
        "--controller-name",
        default="scaled_joint_trajectory_controller",
        help="UR arm controller name. Use joint_trajectory_controller for fake hardware.",
    )
    parser.add_argument("--arm-joint-names", default=",".join(UR5_JOINT_NAMES))
    parser.add_argument("--trajectory-time-sec", type=float, default=2.0)
    parser.add_argument(
        "--trajectory-window-size",
        type=int,
        default=1,
        help=(
            "Number of contiguous JSONL joint targets to send in each multi-point trajectory goal. "
            "1 preserves legacy point-by-point replay."
        ),
    )
    parser.add_argument("--startup-trajectory-time-sec", type=float, default=3.0)
    parser.add_argument(
        "--startup-max-joint-speed-rad-s",
        type=float,
        default=0.35,
        help=(
            "Auto-stretch the move-to-start duration so the largest startup joint delta "
            "does not exceed this nominal speed."
        ),
    )
    parser.add_argument("--goal-time-tolerance-sec", type=float, default=0.5)
    parser.add_argument("--action-timeout-sec", type=float, default=10.0)
    parser.add_argument("--joint-tolerance-rad", type=float, default=0.05)
    parser.add_argument("--wait-after-goal-sec", type=float, default=0.1)
    parser.add_argument("--command-joint-tol-rad", type=float, default=0.05)
    parser.add_argument(
        "--skip-command-if-close-rad",
        type=float,
        default=1e-3,
        help="Skip sending a trajectory point only when the robot is already this close to it.",
    )
    parser.add_argument("--startup-joint-tol-rad", type=float, default=0.20)
    parser.add_argument("--move-to-start", dest="move_to_start", action="store_true", default=True)
    parser.add_argument("--no-move-to-start", dest="move_to_start", action="store_false")
    parser.add_argument(
        "--switch-controller-if-available",
        dest="switch_controller_if_available",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-switch-controller-if-available",
        dest="switch_controller_if_available",
        action="store_false",
    )
    parser.add_argument(
        "--resend-robot-program-if-available",
        dest="resend_robot_program_if_available",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-resend-robot-program-if-available",
        dest="resend_robot_program_if_available",
        action="store_false",
    )
    parser.add_argument(
        "--dashboard-play-if-available",
        dest="dashboard_play_if_available",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--send-gripper",
        dest="send_gripper",
        action="store_true",
        default=False,
    )
    parser.add_argument("--no-send-gripper", dest="send_gripper", action="store_false")
    parser.add_argument("--gripper-action-name", default="/robotiq_2f_urcap_adapter/gripper_command")
    parser.add_argument("--robotiq-open-width-m", type=float, default=0.085)
    parser.add_argument("--robotiq-closed-width-m", type=float, default=0.0)
    parser.add_argument("--robotiq-max-effort-n", type=float, default=120.0)
    parser.add_argument("--robotiq-max-speed-m-s", type=float, default=0.15)
    parser.add_argument("--require-gripper-server", action="store_true", default=False)
    parser.add_argument(
        "--resend-robot-program-service",
        default="/io_and_status_controller/resend_robot_program",
    )
    parser.add_argument("--dashboard-play-service", default="/dashboard_client/play")
    parser.add_argument(
        "--switch-controller-service",
        default="/controller_manager/switch_controller",
    )
    parser.add_argument(
        "--ensure-controllers-if-available",
        dest="ensure_controllers_if_available",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-ensure-controllers-if-available",
        dest="ensure_controllers_if_available",
        action="store_false",
    )
    parser.add_argument(
        "--expected-controller-manager-hardware",
        default="auto",
        choices=["auto", "ur", "any"],
        help=(
            "Expected hardware behind /controller_manager. "
            "'auto' requires UR hardware when using scaled_joint_trajectory_controller. "
            "This prevents replay from talking to Gazebo's controller_manager on the wrong ROS graph."
        ),
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    actions_path = Path(args.actions_jsonl).expanduser().resolve()
    if not actions_path.is_file():
        raise FileNotFoundError(f"Missing action trace: {actions_path}")

    rows = _load_rows(actions_path, limit_steps=int(args.limit_steps))
    if not rows:
        raise RuntimeError(f"No replayable target_joint_values found in {actions_path}")

    outdir = Path(args.outdir).expanduser().resolve() / time.strftime("%Y%m%d_%H%M%S")
    outdir.mkdir(parents=True, exist_ok=True)
    report_path = outdir / "replay_report.jsonl"
    summary_path = outdir / "summary.json"

    joint_names = [name.strip() for name in str(args.arm_joint_names).split(",") if name.strip()]
    if len(joint_names) != 6:
        raise ValueError(f"Expected exactly 6 UR5 arm joints, got {joint_names}")
    trajectory_window_size = max(1, int(args.trajectory_window_size))

    rclpy.init()
    node = URActionTraceReplayer(
        joint_state_topic=str(args.joint_state_topic),
        controller_name=str(args.controller_name),
        joint_names=joint_names,
        gripper_action_name=str(args.gripper_action_name),
        resend_robot_program_service=str(args.resend_robot_program_service),
        dashboard_play_service=str(args.dashboard_play_service),
        switch_controller_service=str(args.switch_controller_service),
    )

    try:
        preflight: dict[str, Any] = {}
        expected_hardware_kind = _resolve_expected_hardware_kind(
            str(args.expected_controller_manager_hardware),
            str(args.controller_name),
        )
        preflight["expected_controller_manager_hardware"] = expected_hardware_kind
        preflight["controller_manager_hardware"] = node.inspect_controller_manager_hardware(
            timeout_sec=float(args.action_timeout_sec)
        )
        if expected_hardware_kind == "ur":
            hardware_info = preflight["controller_manager_hardware"]
            if not bool(hardware_info.get("service_available")):
                raise RuntimeError(
                    "Expected a UR controller_manager, but /controller_manager/list_hardware_components "
                    "is unavailable. Ensure the URSim / real-robot driver is running on this ROS domain."
                )
            if bool(hardware_info.get("gazebo_components")):
                raise RuntimeError(
                    "Visible /controller_manager is exposing Gazebo hardware "
                    f"({hardware_info.get('gazebo_components')}). Gazebo and URSim are sharing the same ROS graph. "
                    "Run Gazebo and URSim on different ROS_DOMAIN_ID values before replaying."
                )

        if bool(args.ensure_controllers_if_available):
            preflight["joint_state_broadcaster"] = node.ensure_controller_active(
                controller_name="joint_state_broadcaster",
                deactivate_controllers=[],
                timeout_sec=float(args.action_timeout_sec),
            )
            deactivate = [
                name
                for name in COMMON_TRAJECTORY_CONTROLLERS
                if name != str(args.controller_name).strip().strip("/")
            ]
            preflight["trajectory_controller"] = node.ensure_controller_active(
                controller_name=str(args.controller_name).strip().strip("/"),
                deactivate_controllers=deactivate,
                timeout_sec=float(args.action_timeout_sec),
            )
            for key, controller_name in (
                ("joint_state_broadcaster", "joint_state_broadcaster"),
                ("trajectory_controller", str(args.controller_name).strip().strip("/")),
            ):
                controller_result = preflight.get(key, {})
                if str(controller_result.get("final_state")) != "active":
                    raise RuntimeError(
                        f"Required controller '{controller_name}' did not become active. "
                        f"result={controller_result} "
                        f"hardware={preflight.get('controller_manager_hardware')}"
                    )

        node.wait_for_joint_state(timeout_sec=5.0)

        if bool(args.switch_controller_if_available):
            deactivate = [
                name
                for name in COMMON_TRAJECTORY_CONTROLLERS
                if name != str(args.controller_name).strip().strip("/")
            ]
            preflight["controller_switch"] = node.maybe_switch_controller(
                activate_controller=str(args.controller_name).strip().strip("/"),
                deactivate_controllers=deactivate,
                timeout_sec=float(args.action_timeout_sec),
            )

        if bool(args.resend_robot_program_if_available):
            preflight["resend_robot_program"] = node.maybe_resend_robot_program(
                timeout_sec=float(args.action_timeout_sec)
            )

        if bool(args.dashboard_play_if_available):
            preflight["dashboard_play"] = node.maybe_dashboard_play(
                timeout_sec=float(args.action_timeout_sec)
            )

        startup_target = np.asarray(rows[0].target_joint_values, dtype=np.float64).reshape(-1)
        current = node.current_joint_positions()
        startup_err = _max_abs_joint_err(current, startup_target)
        startup_move_trigger_tol = (
            float(args.startup_joint_tol_rad)
            if trajectory_window_size == 1
            else float(args.skip_command_if_close_rad)
        )
        preflight["startup_joint_max_abs_err_rad"] = startup_err
        preflight["startup_target_joint_values"] = startup_target.tolist()
        preflight["startup_move_trigger_tol_rad"] = float(startup_move_trigger_tol)

        if startup_err > float(startup_move_trigger_tol) and bool(args.move_to_start):
            effective_startup_trajectory_time_sec = max(
                float(args.startup_trajectory_time_sec),
                startup_err / max(float(args.startup_max_joint_speed_rad_s), 1e-6),
            )
            preflight["effective_startup_trajectory_time_sec"] = float(
                effective_startup_trajectory_time_sec
            )
            preflight["move_to_start"] = node.send_arm_goal(
                target=startup_target,
                trajectory_time_sec=float(effective_startup_trajectory_time_sec),
                goal_time_tolerance_sec=float(args.goal_time_tolerance_sec),
                joint_tolerance_rad=float(args.joint_tolerance_rad),
                action_timeout_sec=max(
                    float(args.action_timeout_sec),
                    float(effective_startup_trajectory_time_sec) + 3.0,
                ),
            )
            if float(args.wait_after_goal_sec) > 0.0:
                deadline = time.monotonic() + float(args.wait_after_goal_sec)
                while time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.05)
            startup_ok, startup_joint_err = node.wait_until_close(
                target=startup_target,
                tol_rad=float(args.command_joint_tol_rad),
                timeout_sec=max(
                    float(args.action_timeout_sec),
                    float(effective_startup_trajectory_time_sec) + 1.0,
                ),
            )
            preflight["move_to_start_joint_close_ok"] = bool(startup_ok)
            preflight["move_to_start_joint_max_abs_err_rad"] = float(startup_joint_err)
        else:
            preflight["move_to_start"] = None
            preflight["effective_startup_trajectory_time_sec"] = 0.0

        successful_steps = 0
        max_joint_err = 0.0
        final_joint_positions: list[float] | None = None
        trajectory_windows_requested = 0
        trajectory_windows_sent = 0
        trajectory_points_sent = 0
        point_deadline_slack_sec = max(
            float(args.goal_time_tolerance_sec),
            float(args.wait_after_goal_sec),
            0.5,
        )
        report_handle = report_path.open("w", encoding="utf-8")
        try:
            def _emit_report_row(
                *,
                row: ReplayRow,
                arm_result: dict[str, Any],
                joints_ok: bool,
                joint_err: float,
                gripper_result: dict[str, Any] | None,
                window_index: int,
                window_size: int,
                point_index_in_window: int,
            ) -> None:
                nonlocal successful_steps, max_joint_err
                max_joint_err = max(max_joint_err, float(joint_err))
                successful_steps += int(bool(arm_result.get("accepted")) and bool(joints_ok))
                report_row = {
                    "step": int(row.step),
                    "target_joint_values": row.target_joint_values.tolist(),
                    "arm_result": arm_result,
                    "joint_close_ok": bool(joints_ok),
                    "joint_max_abs_err_rad": float(joint_err),
                    "gripper_result": gripper_result,
                    "trajectory_window_index": int(window_index),
                    "trajectory_window_size": int(window_size),
                    "trajectory_point_index_in_window": int(point_index_in_window),
                }
                report_handle.write(json.dumps(report_row) + "\n")
                report_handle.flush()
                logging.info(
                    "replay_step=%s arm_status=%s joint_close_ok=%s joint_max_abs_err_rad=%.5f",
                    int(row.step),
                    arm_result.get("status"),
                    bool(joints_ok),
                    float(joint_err),
                )

            def _maybe_send_gripper(row: ReplayRow) -> dict[str, Any] | None:
                if not bool(args.send_gripper):
                    return None
                if row.libero_next_gripper_qpos is not None:
                    alpha = _normalized_gripper_closure_from_libero_qpos(
                        row.libero_next_gripper_qpos
                    )
                else:
                    alpha = 0.5 * (float(np.clip(row.gripper_action, -1.0, 1.0)) + 1.0)
                width_m = float(
                    float(args.robotiq_open_width_m)
                    + alpha * (float(args.robotiq_closed_width_m) - float(args.robotiq_open_width_m))
                )
                gripper_result = node.send_gripper_goal(
                    width_m=width_m,
                    max_effort_n=float(args.robotiq_max_effort_n),
                    max_speed_m_s=float(args.robotiq_max_speed_m_s),
                    action_timeout_sec=float(args.action_timeout_sec),
                )
                if bool(args.require_gripper_server) and not bool(gripper_result.get("sent")):
                    raise RuntimeError(f"Gripper send failed at step {row.step}: {gripper_result}")
                return gripper_result

            if trajectory_window_size == 1:
                trajectory_windows_requested = len(rows)
                for window_index, row in enumerate(rows):
                    current_before = node.current_joint_positions()
                    current_err = _max_abs_joint_err(current_before, row.target_joint_values)
                    if current_err <= float(args.skip_command_if_close_rad):
                        arm_result = {
                            "accepted": True,
                            "status": "SKIPPED_ALREADY_AT_TARGET",
                            "result_error_code": 0,
                            "result_error_name": "SUCCESSFUL",
                            "result_error_string": "Command skipped because robot is already within tolerance.",
                        }
                        joints_ok = True
                        joint_err = float(current_err)
                    else:
                        trajectory_windows_sent += 1
                        trajectory_points_sent += 1
                        arm_result = node.send_arm_goal(
                            target=row.target_joint_values,
                            trajectory_time_sec=float(args.trajectory_time_sec),
                            goal_time_tolerance_sec=float(args.goal_time_tolerance_sec),
                            joint_tolerance_rad=float(args.joint_tolerance_rad),
                            action_timeout_sec=max(
                                float(args.action_timeout_sec),
                                float(args.trajectory_time_sec) + 3.0,
                            ),
                        )
                        if float(args.wait_after_goal_sec) > 0.0:
                            deadline = time.monotonic() + float(args.wait_after_goal_sec)
                            while time.monotonic() < deadline:
                                rclpy.spin_once(node, timeout_sec=0.05)

                        joints_ok, joint_err = node.wait_until_close(
                            target=row.target_joint_values,
                            tol_rad=float(args.command_joint_tol_rad),
                            timeout_sec=max(
                                float(args.action_timeout_sec),
                                float(args.trajectory_time_sec) + 1.0,
                            ),
                        )

                    _emit_report_row(
                        row=row,
                        arm_result=arm_result,
                        joints_ok=joints_ok,
                        joint_err=joint_err,
                        gripper_result=_maybe_send_gripper(row),
                        window_index=window_index,
                        window_size=1,
                        point_index_in_window=0,
                    )
            else:
                windows = _build_replay_windows(rows, window_size=trajectory_window_size)
                trajectory_windows_requested = len(windows)
                for window_index, window_rows in enumerate(windows):
                    current_before = node.current_joint_positions()
                    send_rows: list[tuple[int, ReplayRow]] = []

                    for original_point_index, row in enumerate(window_rows):
                        current_err = _max_abs_joint_err(current_before, row.target_joint_values)
                        if not send_rows and current_err <= float(args.skip_command_if_close_rad):
                            _emit_report_row(
                                row=row,
                                arm_result={
                                    "accepted": True,
                                    "status": "SKIPPED_ALREADY_AT_TARGET",
                                    "result_error_code": 0,
                                    "result_error_name": "SUCCESSFUL",
                                    "result_error_string": (
                                        "Command skipped because robot is already within tolerance."
                                    ),
                                },
                                joints_ok=True,
                                joint_err=float(current_err),
                                gripper_result=_maybe_send_gripper(row),
                                window_index=window_index,
                                window_size=len(window_rows),
                                point_index_in_window=original_point_index,
                            )
                            current_before = np.asarray(row.target_joint_values, dtype=np.float64)
                            continue
                        send_rows.append((original_point_index, row))

                    if not send_rows:
                        continue

                    trajectory_windows_sent += 1
                    trajectory_points_sent += len(send_rows)
                    goal_timeout_sec = max(
                        float(args.action_timeout_sec),
                        len(send_rows) * float(args.trajectory_time_sec) + 3.0,
                    )
                    goal_handle, rejection = node.start_arm_goal_points(
                        targets=[row.target_joint_values for _, row in send_rows],
                        point_spacing_sec=float(args.trajectory_time_sec),
                        goal_time_tolerance_sec=float(args.goal_time_tolerance_sec),
                        joint_tolerance_rad=float(args.joint_tolerance_rad),
                        action_timeout_sec=goal_timeout_sec,
                    )
                    if rejection is not None:
                        for original_point_index, row in send_rows:
                            current_err = _max_abs_joint_err(
                                node.current_joint_positions(), row.target_joint_values
                            )
                            _emit_report_row(
                                row=row,
                                arm_result=rejection,
                                joints_ok=False,
                                joint_err=float(current_err),
                                gripper_result=None,
                                window_index=window_index,
                                window_size=len(window_rows),
                                point_index_in_window=original_point_index,
                            )
                        continue

                    goal_start_monotonic = time.monotonic()
                    point_results: list[tuple[int, ReplayRow, bool, float, dict[str, Any] | None]] = []
                    for point_index, (original_point_index, row) in enumerate(send_rows):
                        scheduled_time = goal_start_monotonic + (
                            (point_index + 1) * float(args.trajectory_time_sec)
                        )
                        timeout_sec = max(
                            0.0,
                            scheduled_time + point_deadline_slack_sec - time.monotonic(),
                        )
                        joints_ok, joint_err = node.wait_until_close(
                            target=row.target_joint_values,
                            tol_rad=float(args.command_joint_tol_rad),
                            timeout_sec=timeout_sec,
                        )
                        point_results.append(
                            (
                                original_point_index,
                                row,
                                joints_ok,
                                float(joint_err),
                                _maybe_send_gripper(row),
                            )
                        )

                    arm_result = node.wait_for_arm_goal_result(
                        goal_handle=goal_handle,
                        action_timeout_sec=goal_timeout_sec,
                    )
                    if float(args.wait_after_goal_sec) > 0.0:
                        deadline = time.monotonic() + float(args.wait_after_goal_sec)
                        while time.monotonic() < deadline:
                            rclpy.spin_once(node, timeout_sec=0.05)

                    for original_point_index, row, joints_ok, joint_err, gripper_result in (
                        point_results
                    ):
                        _emit_report_row(
                            row=row,
                            arm_result=arm_result,
                            joints_ok=joints_ok,
                            joint_err=float(joint_err),
                            gripper_result=gripper_result,
                            window_index=window_index,
                            window_size=len(window_rows),
                            point_index_in_window=original_point_index,
                        )

            final_joint_positions = node.current_joint_positions().tolist()
        finally:
            report_handle.close()

        summary = {
            "actions_jsonl": str(actions_path),
            "report_path": str(report_path),
            "steps_requested": len(rows),
            "steps_successful": int(successful_steps),
            "max_joint_abs_err_rad": float(max_joint_err),
            "controller_name": str(args.controller_name),
            "send_gripper": bool(args.send_gripper),
            "trajectory_window_size": int(max(1, int(args.trajectory_window_size))),
            "trajectory_windows_requested": int(trajectory_windows_requested),
            "trajectory_windows_sent": int(trajectory_windows_sent),
            "trajectory_points_sent": int(trajectory_points_sent),
            "point_deadline_slack_sec": float(point_deadline_slack_sec),
            "final_target_joint_values": rows[-1].target_joint_values.tolist(),
            "final_joint_positions": final_joint_positions,
            "final_joint_abs_err_rad": (
                _max_abs_joint_err(final_joint_positions, rows[-1].target_joint_values)
                if final_joint_positions is not None
                else None
            ),
            "preflight": preflight,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logging.info("Replay summary written to %s", summary_path)
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
