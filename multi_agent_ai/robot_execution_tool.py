from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .config import REPO_ROOT, resolve_workspace_path


@dataclass
class RobotCommandResult:
    ok: bool
    message: str
    output: str = ""


class RobotProgramExecutorClient:
    """Small shell-backed client for the existing ROS2 program executor."""

    def __init__(self, ros_domain_id: int = 77) -> None:
        self.ros_domain_id = int(ros_domain_id)

    def _run_ros(self, command: str, timeout: float = 20.0) -> RobotCommandResult:
        ws_setup = resolve_workspace_path("/workspace/ros2_ws/install/setup.bash")
        setup = (
            "source /opt/ros/humble/setup.bash && "
            f"source {ws_setup} && "
            f"export ROS_DOMAIN_ID={self.ros_domain_id} && "
        )
        proc = subprocess.run(
            ["/bin/bash", "-lc", setup + command],
            cwd=str(REPO_ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        return RobotCommandResult(proc.returncode == 0, "ok" if proc.returncode == 0 else "failed", proc.stdout or "")

    @staticmethod
    def _program_arg(path: Path) -> str:
        program_arg = str(path)
        try:
            rel = path.resolve().relative_to(REPO_ROOT)
            program_arg = f"/workspace/{rel}"
        except Exception:
            pass
        return program_arg

    def wait_until_ready(self, timeout: float = 45.0) -> RobotCommandResult:
        deadline = time.time() + float(timeout)
        last = RobotCommandResult(False, "not checked")
        while time.time() < deadline:
            last = self._run_ros("ros2 service list | grep -q '^/ur5_program_executor/load_program$'", timeout=5.0)
            if last.ok:
                return RobotCommandResult(True, "UR5 program executor is ready.")
            time.sleep(1.0)
        return RobotCommandResult(False, "UR5 program executor did not become ready.", last.output)

    def load_program(self, program_path: str | Path) -> RobotCommandResult:
        path = resolve_workspace_path(program_path)
        if not path.exists():
            return RobotCommandResult(False, f"Program file not found: {path}")
        # The executor may run in /workspace inside the container, so prefer that path if possible.
        program_arg = self._program_arg(path)
        set_res = self._run_ros(f"ros2 param set /ur5_program_executor program_file '{program_arg}'", timeout=10.0)
        if not set_res.ok:
            return set_res
        load_res = self._run_ros("ros2 service call /ur5_program_executor/load_program std_srvs/srv/Trigger '{}'", timeout=15.0)
        return load_res

    def execute_loaded(self) -> RobotCommandResult:
        return self._run_ros("ros2 service call /ur5_program_executor/execute_program std_srvs/srv/Trigger '{}'", timeout=10.0)

    def stop(self) -> RobotCommandResult:
        return self._run_ros("ros2 service call /ur5_program_executor/stop std_srvs/srv/Trigger '{}'", timeout=10.0)

    def get_state(self) -> tuple[RobotCommandResult, dict]:
        result = self._run_ros("ros2 service call /ur5_program_executor/get_state std_srvs/srv/Trigger '{}'", timeout=8.0)
        if not result.ok:
            return result, {}
        match = re.search(r"\{.*\}", result.output, flags=re.DOTALL)
        if not match:
            return RobotCommandResult(False, "Could not parse executor state.", result.output), {}
        try:
            return result, json.loads(match.group(0))
        except Exception as exc:
            return RobotCommandResult(False, f"Could not decode executor state: {exc}", result.output), {}

    def wait_until_idle(self, timeout: float = 120.0) -> RobotCommandResult:
        deadline = time.time() + float(timeout)
        last_output = ""
        while time.time() < deadline:
            result, state = self.get_state()
            last_output = result.output
            if result.ok and state:
                current = str(state.get("state", ""))
                if current not in {"EXECUTING", "PAUSED"}:
                    if current == "ERROR":
                        return RobotCommandResult(False, "Executor entered ERROR state.", json.dumps(state))
                    return RobotCommandResult(True, f"Executor is {current}.", json.dumps(state))
            time.sleep(0.5)
        return RobotCommandResult(False, "Timed out waiting for program executor to become idle.", last_output)

    def execute_program(self, program_path: str | Path, *, wait: bool = True, timeout: float = 120.0) -> RobotCommandResult:
        loaded = self.load_program(program_path)
        if not loaded.ok:
            return loaded
        executed = self.execute_loaded()
        if not executed.ok:
            return executed
        if not wait:
            return RobotCommandResult(True, f"Started program: {program_path}", loaded.output + "\n" + executed.output)
        idle = self.wait_until_idle(timeout=timeout)
        return RobotCommandResult(
            idle.ok,
            f"Completed program: {program_path}" if idle.ok else f"Program did not complete cleanly: {program_path}",
            loaded.output + "\n" + executed.output + "\n" + idle.output,
        )

    def execute_program_until_tcp_z(
        self,
        program_path: str | Path,
        *,
        stop_z_m: float,
        base_frame: str = "base_link",
        tcp_frame: str = "tool0",
        timeout: float = 60.0,
        descending_samples: int = 3,
        descending_epsilon_m: float = 0.00025,
    ) -> RobotCommandResult:
        try:
            import rclpy
            from rclpy.duration import Duration
            from rclpy.time import Time
            from tf2_ros import Buffer, TransformException, TransformListener
        except Exception as exc:
            return RobotCommandResult(False, f"TF dependencies are not importable: {exc}")

        if not rclpy.ok():
            rclpy.init(args=None)
        node = rclpy.create_node("agentic_tf_guard_stop")
        tf_buffer = Buffer()
        TransformListener(tf_buffer, node)

        started = self.execute_program(program_path, wait=False)
        if not started.ok:
            node.destroy_node()
            return started

        deadline = time.time() + float(timeout)
        last_z: float | None = None
        down_count = 0
        last_tf_error = ""
        try:
            while time.time() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
                try:
                    transform = tf_buffer.lookup_transform(
                        str(base_frame),
                        str(tcp_frame),
                        Time(),
                        timeout=Duration(seconds=0.05),
                    )
                    z = float(transform.transform.translation.z)
                    if last_z is not None and z < last_z - float(descending_epsilon_m):
                        down_count += 1
                    else:
                        down_count = 0
                    last_z = z
                    if z <= float(stop_z_m) and down_count >= int(descending_samples):
                        stopped = self.stop()
                        return RobotCommandResult(
                            stopped.ok,
                            f"TF guard stopped pregrasp at z={z:.4f}m.",
                            started.output + "\n" + stopped.output,
                        )
                except TransformException as exc:
                    last_tf_error = str(exc)

            stopped = self.stop()
            return RobotCommandResult(
                False,
                f"Timed out waiting for TF guard height. Last TF error: {last_tf_error}",
                started.output + "\n" + stopped.output,
            )
        finally:
            node.destroy_node()


def start_real_ur5_stack(program_path: str | Path, *, timeout: float = 35.0) -> RobotCommandResult:
    """Start the existing real-UR5 launch script for the latest program.

    The launch script owns tmux/ROS process setup. This function only starts it
    and returns its immediate shell output; callers still wait for the executor
    service before issuing program load/execute calls.
    """
    path = resolve_workspace_path(program_path)
    if not path.exists():
        return RobotCommandResult(False, f"Program file not found: {path}")
    program_arg = RobotProgramExecutorClient._program_arg(path)
    script = REPO_ROOT / "launch_all.sh"
    if not script.exists():
        return RobotCommandResult(False, f"Real UR5 launch script not found: {script}")
    command = f"cd {shlex.quote(str(REPO_ROOT))} && {shlex.quote(str(script))} --real --no-ui --program {shlex.quote(program_arg)}"
    proc = subprocess.run(
        ["/bin/bash", "-lc", command],
        cwd=str(REPO_ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    return RobotCommandResult(
        ok=proc.returncode == 0,
        message="Started real UR5 stack." if proc.returncode == 0 else "Real UR5 stack launch failed.",
        output=proc.stdout or "",
    )


def read_gripper_state_once(timeout_sec: float = 2.0) -> dict | None:
    """Best-effort one-shot gripper state reader.

    Returns None when ROS is not importable or no gripper joint state arrives.
    """
    try:
        import rclpy
        from sensor_msgs.msg import JointState
    except Exception:
        return None

    state: dict | None = None

    def cb(msg):
        nonlocal state
        names = list(msg.name)
        if len(names) == 1 or any("gripper" in name.lower() or "finger" in name.lower() for name in names):
            state = {
                "name": names,
                "position": list(msg.position),
                "velocity": list(msg.velocity),
                "effort": list(msg.effort),
            }

    if not rclpy.ok():
        rclpy.init(args=None)
    node = rclpy.create_node("agentic_gripper_state_probe")
    node.create_subscription(JointState, "/joint_states", cb, 10)
    import time

    deadline = time.time() + timeout_sec
    while time.time() < deadline and state is None:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    return state


def read_tf_transform_once(parent_frame: str, child_frame: str, timeout_sec: float = 2.0) -> dict | None:
    try:
        import rclpy
        from rclpy.duration import Duration
        from rclpy.time import Time
        from tf2_ros import Buffer, TransformException, TransformListener
    except Exception:
        return None

    if not rclpy.ok():
        rclpy.init(args=None)
    node = rclpy.create_node("agentic_tf_pose_probe")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)

    deadline = time.time() + float(timeout_sec)
    try:
        while time.time() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            try:
                transform = tf_buffer.lookup_transform(
                    str(parent_frame),
                    str(child_frame),
                    Time(),
                    timeout=Duration(seconds=0.05),
                )
                tr = transform.transform.translation
                rot = transform.transform.rotation
                return {
                    "parent_frame": str(parent_frame),
                    "child_frame": str(child_frame),
                    "translation": [float(tr.x), float(tr.y), float(tr.z)],
                    "rotation_xyzw": [float(rot.x), float(rot.y), float(rot.z), float(rot.w)],
                }
            except TransformException:
                continue
    finally:
        node.destroy_node()
    return None
