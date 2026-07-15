"""Vision-guided grasp correction agent.

Runs a live TabletopTwinDetector capture plus a TCP TF lookup to compute a
base-frame XY correction for the cube target, then rewrites the guarded
attempt + rejoin .prog files in place so the manual UR5 handoff picks the
cube even when the digital-twin layout differs from the real table.

The agent also reports gripper state after a manual attempt to decide whether
the grasp succeeded, and exposes a smoothing routine that turns the previous
single-jump rejoin into a phased multi-waypoint walk back into the policy
trajectory (no jerks, no veering).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import ensure_output_dir, load_yaml, resolve_workspace_path
from .guarded_grasp import (
    GuardedGraspRealExecutionAgent,
    _base_xy_to_vector,
    _clamp_correction,
    _find_rejoin_joints_after_close,
    _format_deg,
    _load_action_rows,
    _table_to_robot_vector,
    _wrist_3_offset_rad_from_cfg,
)
from .robot_execution_tool import read_gripper_state_once, read_tf_transform_once
from .robot_execution_tool import RobotProgramExecutorClient
from .schemas import GuardedProgramResult


@dataclass
class VisionCorrectionReport:
    ok: bool
    message: str
    base_dx_m: float = 0.0
    base_dy_m: float = 0.0
    raw_base_dx_m: float = 0.0
    raw_base_dy_m: float = 0.0
    distance_m: float = 0.0
    source_cube: str | None = None
    cube_board_xy_m: tuple[float, float] | None = None
    tcp_base_xy_m: tuple[float, float] | None = None
    cube_base_xy_m: tuple[float, float] | None = None
    overlay_path: str | None = None
    snapshot_path: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = self.__dict__.copy()
        return data


def _split_distance(total: float, parts: int) -> list[float]:
    """Split a positive distance into N near-equal segments (no zeros)."""
    if total <= 1e-6 or parts <= 1:
        return [float(total)] if total > 1e-6 else []
    chunk = float(total) / float(parts)
    return [chunk for _ in range(parts)]


class VisionServoGraspAgent:
    """Vision-driven correction + smooth rejoin layered on the guarded grasp."""

    def __init__(self, registry_path=None) -> None:
        self.registry_path = registry_path
        self.registry = load_yaml(registry_path) if registry_path else load_yaml()
        self.guarded = GuardedGraspRealExecutionAgent(registry_path=registry_path)
        self.cfg = dict(self.registry.get("guarded_grasp", {}))
        self.servo_cfg = dict(self.registry.get("vision_servo", {}))

    # ------------------------------------------------------------------
    # Camera / TF based correction
    # ------------------------------------------------------------------
    def _read_grasp_center_pose(self) -> tuple[dict | None, str]:
        """Use finger-tip TF when available, otherwise fall back to the TCP."""
        base_frame = str(self.cfg.get("base_frame", "base_link"))
        frames = [str(v) for v in self.cfg.get("grasp_center_frames", []) if str(v).strip()]
        translations: list[np.ndarray] = []
        used_frames: list[str] = []
        for frame in frames:
            pose = read_tf_transform_once(
                base_frame,
                frame,
                timeout_sec=float(self.cfg.get("tf_lookup_timeout_s", 2.0)),
            )
            if pose is None:
                continue
            translations.append(np.asarray(pose["translation"], dtype=np.float64))
            used_frames.append(frame)
        if len(translations) >= 2:
            mean_translation = np.mean(np.vstack(translations), axis=0)
            return {
                "parent_frame": base_frame,
                "child_frame": "finger_tip_average",
                "translation": [float(v) for v in mean_translation],
                "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
            }, f"finger_tip_average({','.join(used_frames)})"

        fallback_frames = [
            str(self.cfg.get("grasp_center_frame", "") or ""),
            str(self.cfg.get("tcp_frame", "tool0")),
        ]
        for frame in fallback_frames:
            if not frame:
                continue
            pose = read_tf_transform_once(
                base_frame,
                frame,
                timeout_sec=float(self.cfg.get("tf_lookup_timeout_s", 2.0)),
            )
            if pose is not None:
                return pose, frame
        return None, "no configured grasp-center/TCP TF available"

    def _safe_height_status(self, grasp_pose: dict) -> tuple[bool, str, float | None, dict[str, Any]]:
        cube_top_z = self.cfg.get("cube_top_z_base_m")
        if cube_top_z is None or str(cube_top_z).strip().lower() in {"", "none", "null"}:
            return False, "cube_top_z_base_m is not configured", None, {}
        z = float(grasp_pose["translation"][2])
        cube_z = float(cube_top_z)
        safe_clearance = float(self.cfg.get("safe_clearance_m", 0.020))
        target_safe_z = cube_z + safe_clearance
        tolerance = float(self.servo_cfg.get("safe_height_tolerance_m", 0.012))
        min_descent = float(self.cfg.get("min_guarded_descent_m", 0.004))
        max_descent = float(self.cfg.get("max_guarded_descent_m", 0.070))
        descent = z - cube_z
        extras = {
            "grasp_center_z_m": z,
            "cube_top_z_base_m": cube_z,
            "target_safe_z_m": target_safe_z,
            "safe_clearance_m": safe_clearance,
            "safe_height_tolerance_m": tolerance,
            "guarded_descent_m": descent,
        }
        if descent < min_descent:
            return (
                False,
                f"grasp center is too low for autonomous assist: z={z:.4f}m, close plane={cube_z:.4f}m",
                None,
                extras,
            )
        if descent > max_descent:
            return (
                False,
                f"grasp center is too high for bounded descent: z={z:.4f}m, close plane={cube_z:.4f}m",
                None,
                extras,
            )
        if abs(z - target_safe_z) > tolerance:
            return (
                False,
                f"robot is not at the configured safe height: z={z:.4f}m, target={target_safe_z:.4f}m",
                descent,
                extras,
            )
        return True, f"safe-height check passed at z={z:.4f}m", descent, extras

    def compute_live_correction(
        self,
        prepared: GuardedProgramResult,
        *,
        require_safe_height: bool = True,
    ) -> VisionCorrectionReport:
        """Re-capture the digital-twin camera and compute a base-frame XY shift."""
        if not bool(self.cfg.get("auto_xy_alignment_enabled", True)):
            return VisionCorrectionReport(False, "auto_xy_alignment disabled in registry")

        origin_cfg = self.cfg.get("board_origin_base_xy_m")
        x_axis = self.guarded._normalised_xy(self.cfg.get("board_x_axis_base_xy"))
        y_axis = self.guarded._normalised_xy(self.cfg.get("board_y_axis_base_xy"))
        if origin_cfg is None or x_axis is None or y_axis is None:
            return VisionCorrectionReport(False, "board axis calibration missing")
        origin = np.asarray(origin_cfg, dtype=np.float64).reshape(-1)
        if origin.size < 2:
            return VisionCorrectionReport(False, "board_origin_base_xy_m must have 2 entries")

        task_id = prepared.metadata.get("task_id")
        try:
            task_id = int(task_id) if task_id is not None else None
        except Exception:
            task_id = None
        source_cube = self.guarded._source_cube_for_task(task_id)
        if not source_cube:
            return VisionCorrectionReport(False, "task source_cube not resolvable")

        try:
            from .digital_twin_validator import DigitalTwinSceneValidationAgent
        except Exception as exc:
            return VisionCorrectionReport(False, f"digital twin import failed: {exc}")

        from .schemas import TaskSelection

        task_cfg = dict(self.registry.get("tasks", {})).get(int(task_id), {}) if task_id is not None else {}
        selection = TaskSelection(
            intent="robot_task",
            text="vision servo correction",
            task_id=task_id,
            source_cube=source_cube,
            target_bin=str(task_cfg.get("target_bin") or "") if task_cfg else None,
        )
        scene = DigitalTwinSceneValidationAgent(registry_path=self.registry_path).validate(selection)
        if not scene.ok:
            return VisionCorrectionReport(
                False,
                f"scene validation failed: {'; '.join(scene.messages[:2]) or 'unknown error'}",
                overlay_path=scene.overlay_path,
                snapshot_path=scene.snapshot_path,
            )
        cubes = dict(scene.metrics.get("cubes_board_xy", {}))
        if source_cube not in cubes:
            return VisionCorrectionReport(
                False,
                f"source cube {source_cube} not detected in live frame",
                overlay_path=scene.overlay_path,
                snapshot_path=scene.snapshot_path,
            )
        cube_board = np.asarray(cubes[source_cube], dtype=np.float64).reshape(-1)
        if cube_board.size < 2:
            return VisionCorrectionReport(False, f"source cube XY malformed: {cube_board.tolist()}")

        grasp_pose, pose_source = self._read_grasp_center_pose()
        if grasp_pose is None:
            return VisionCorrectionReport(
                False,
                f"no live grasp-center TF available ({pose_source}); ROS bringup may not be running",
                overlay_path=scene.overlay_path,
                snapshot_path=scene.snapshot_path,
            )
        safe_ok, safe_message, guarded_descent, safe_extras = self._safe_height_status(grasp_pose)
        if require_safe_height and not safe_ok:
            return VisionCorrectionReport(
                False,
                safe_message,
                overlay_path=scene.overlay_path,
                snapshot_path=scene.snapshot_path,
                extras={"grasp_pose_source": pose_source, **safe_extras},
            )

        grasp_xy = np.asarray(grasp_pose["translation"][:2], dtype=np.float64)
        tcp_offset = np.asarray(self.cfg.get("tcp_to_grasp_center_base_xy_m") or [0.0, 0.0], dtype=np.float64).reshape(-1)
        if len(self.cfg.get("grasp_center_frames", []) or []) < 2 and tcp_offset.size >= 2:
            grasp_xy = grasp_xy + tcp_offset[:2]

        cube_base_xy = origin[:2] + (float(cube_board[0]) * x_axis) + (float(cube_board[1]) * y_axis)
        delta = cube_base_xy - grasp_xy
        max_corr = float(self.cfg.get("max_correction_m", 0.040))
        min_corr = float(self.cfg.get("min_correction_m", 0.005))
        dx, dy, _within = _clamp_correction(float(delta[0]), float(delta[1]), max_corr, min_corr)
        magnitude = math.hypot(dx, dy)
        return VisionCorrectionReport(
            ok=True,
            message=(
                f"vision correction source={source_cube} raw=({delta[0] * 1000:+.1f},{delta[1] * 1000:+.1f})mm "
                f"applied=({dx * 1000:+.1f},{dy * 1000:+.1f})mm"
            ),
            base_dx_m=dx,
            base_dy_m=dy,
            raw_base_dx_m=float(delta[0]),
            raw_base_dy_m=float(delta[1]),
            distance_m=magnitude,
            source_cube=source_cube,
            cube_board_xy_m=(float(cube_board[0]), float(cube_board[1])),
            tcp_base_xy_m=(float(grasp_xy[0]), float(grasp_xy[1])),
            cube_base_xy_m=(float(cube_base_xy[0]), float(cube_base_xy[1])),
            overlay_path=scene.overlay_path,
            snapshot_path=scene.snapshot_path,
            extras={
                "grasp_pose_source": pose_source,
                "safe_height_message": safe_message,
                "guarded_descent_m": guarded_descent,
                **safe_extras,
            },
        )

    # ------------------------------------------------------------------
    # File rewrite helpers
    # ------------------------------------------------------------------
    def _phased_attempt_lines(
        self,
        *,
        base_dx_m: float,
        base_dy_m: float,
        guarded_descent_m: float,
        gripper_wait_s: float,
        lift_m: float,
        report_message: str | None = None,
    ) -> list[str]:
        approach_speed = float(self.servo_cfg.get("approach_speed", 0.12))
        descent_speed = float(self.servo_cfg.get("descent_speed", 0.10))
        final_descent_speed = float(self.servo_cfg.get("final_descent_speed", 0.05))
        lift_speed = float(self.servo_cfg.get("lift_speed", 0.10))
        xy_segments = max(1, int(self.servo_cfg.get("xy_correction_segments", 2)))
        descent_split_ratio = float(self.servo_cfg.get("descent_split_ratio", 0.65))
        descent_split_ratio = max(0.30, min(0.90, descent_split_ratio))
        post_open_wait = max(0.0, float(self.servo_cfg.get("post_open_wait_s", 0.15)))
        post_xy_wait = max(0.0, float(self.servo_cfg.get("post_xy_wait_s", 0.08)))
        post_approach_wait = max(0.0, float(self.servo_cfg.get("post_approach_wait_s", 0.08)))

        lines = ["# Vision-guided guarded grasp attempt generated by multi_agent_ai"]
        if report_message:
            lines.append(f"# {report_message}")

        lines.append(f"set_speed({approach_speed:.3f})")
        lines.append("opengripper")
        if post_open_wait > 0.0:
            lines.append(f"wait({post_open_wait:.3f})")

        magnitude = math.hypot(base_dx_m, base_dy_m)
        if magnitude > 1e-5:
            unit_x = base_dx_m / magnitude
            unit_y = base_dy_m / magnitude
            for seg_dist in _split_distance(magnitude, xy_segments):
                lines.append(
                    f"moverelative([{unit_x:.8f}, {unit_y:.8f}, 0.00000000], {seg_dist:.6f})"
                )
                if post_xy_wait > 0.0:
                    lines.append(f"wait({post_xy_wait:.3f})")

        if guarded_descent_m > 0.0:
            approach_z = max(0.0, guarded_descent_m * descent_split_ratio)
            final_z = max(0.0, guarded_descent_m - approach_z)
            if approach_z > 1e-5:
                lines.append(f"set_speed({descent_speed:.3f})")
                lines.append(f"moverelative(down, {approach_z:.6f})")
                if post_approach_wait > 0.0:
                    lines.append(f"wait({post_approach_wait:.3f})")
            if final_z > 1e-5:
                lines.append(f"set_speed({final_descent_speed:.3f})")
                lines.append(f"moverelative(down, {final_z:.6f})")

        lines.append("closegripper")
        if gripper_wait_s > 0.0:
            lines.append(f"wait({gripper_wait_s:.3f})")
        if lift_m > 0.0:
            lines.append(f"set_speed({lift_speed:.3f})")
            lines.append(f"moverelative(up, {lift_m:.6f})")
        return lines

    def _smooth_rejoin_lines(
        self,
        actions_jsonl: Path,
        rejoin_after_close_steps: int,
    ) -> tuple[list[str], list[float] | None, list[list[float]]]:
        rows = _load_action_rows(actions_jsonl)
        close_idx = None
        for idx, row in enumerate(rows):
            gripper_action = row.get("gripper_action")
            if gripper_action is not None and float(gripper_action) > 0.5:
                close_idx = idx
                break

        final_rejoin = _find_rejoin_joints_after_close(actions_jsonl, rejoin_after_close_steps)
        if final_rejoin is None or close_idx is None:
            return ["# WARNING: smooth rejoin unavailable; no action trace data."], None, []

        waypoint_count = max(2, int(self.servo_cfg.get("smooth_rejoin_waypoints", 5)))
        rejoin_total = max(2, int(rejoin_after_close_steps))
        offsets: list[int] = []
        for k in range(1, waypoint_count + 1):
            offsets.append(max(1, min(rejoin_total, int(round(rejoin_total * k / waypoint_count)))))
        # de-duplicate while preserving order
        seen: set[int] = set()
        unique_offsets: list[int] = []
        for off in offsets:
            if off in seen:
                continue
            seen.add(off)
            unique_offsets.append(off)

        waypoints: list[list[float]] = []
        for off in unique_offsets:
            target_idx = min(len(rows) - 1, close_idx + off)
            joints = rows[target_idx].get("target_joint_values")
            if isinstance(joints, list) and len(joints) == 6:
                waypoints.append([float(v) for v in joints])
        if not waypoints:
            return ["# WARNING: smooth rejoin unavailable; trace missing target_joint_values."], final_rejoin, []
        # Always end on the canonical rejoin target so the post-rejoin segment lines up.
        if waypoints[-1] != final_rejoin:
            waypoints[-1] = final_rejoin

        speed_start = float(self.servo_cfg.get("smooth_rejoin_speed_start", 0.10))
        speed_end = float(self.servo_cfg.get("smooth_rejoin_speed_end", 0.22))
        speed_end = max(speed_start, speed_end)
        wrist_3_offset_rad = _wrist_3_offset_rad_from_cfg(self.cfg)
        lines: list[str] = [
            "# Vision-smoothed rejoin generated by multi_agent_ai",
            f"# wrist_3_offset_deg={math.degrees(wrist_3_offset_rad):.6f}",
        ]
        n = len(waypoints)
        for i, joints in enumerate(waypoints):
            t = i / max(1, n - 1) if n > 1 else 1.0
            speed = speed_start + (speed_end - speed_start) * t
            lines.append(f"set_speed({speed:.3f})")
            lines.append(f"movetojoint([{_format_deg(joints, wrist_3_offset_rad=wrist_3_offset_rad)}])")
        return lines, final_rejoin, waypoints

    def _apply_correction_to_attempt(
        self,
        prepared: GuardedProgramResult,
        report: VisionCorrectionReport | None,
    ) -> tuple[Path, dict[str, Any]]:
        attempt_path_str = prepared.metadata.get("guarded_attempt_program")
        if not attempt_path_str:
            outdir = ensure_output_dir(self.cfg.get("output_dir", "outputs/agentic_exhibit/guarded_programs"))
            attempt_path = outdir / "latest_policy_actions_guarded_attempt.prog"
        else:
            attempt_path = resolve_workspace_path(attempt_path_str)

        if report is not None and report.ok:
            base_dx, base_dy = report.base_dx_m, report.base_dy_m
            origin_msg = report.message
        else:
            base_dx, base_dy = 0.0, 0.0
            if bool(self.servo_cfg.get("allow_manual_correction_fallback", False)):
                x_axis = self.guarded._normalised_xy(self.cfg.get("board_x_axis_base_xy"))
                y_axis = self.guarded._normalised_xy(self.cfg.get("board_y_axis_base_xy"))
                manual_dx, manual_dy = prepared.correction_m
                if x_axis is not None and y_axis is not None:
                    base_delta = (manual_dx * x_axis) + (manual_dy * y_axis)
                    base_dx, base_dy = float(base_delta[0]), float(base_delta[1])
                else:
                    vec, dist = _table_to_robot_vector(manual_dx, manual_dy)
                    base_dx = vec[0] * dist
                    base_dy = vec[1] * dist
            origin_msg = (
                "vision correction unavailable; using manual table-frame offset"
                if report is None
                else f"vision correction unavailable; {report.message}"
            )

        guarded_descent = max(0.0, float(self.cfg.get("guarded_descent_m", 0.020)))
        if report is not None and report.ok:
            try:
                live_descent = report.extras.get("guarded_descent_m")
                if live_descent is not None:
                    guarded_descent = max(0.0, float(live_descent))
            except Exception:
                pass
        gripper_wait = max(0.0, float(self.cfg.get("gripper_wait_s", 0.35)))
        lift = max(0.0, float(self.cfg.get("lift_after_grasp_m", 0.015)))

        lines = self._phased_attempt_lines(
            base_dx_m=base_dx,
            base_dy_m=base_dy,
            guarded_descent_m=guarded_descent,
            gripper_wait_s=gripper_wait,
            lift_m=lift,
            report_message=origin_msg,
        )
        attempt_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

        magnitude = math.hypot(base_dx, base_dy)
        info = {
            "attempt_program": str(attempt_path),
            "vision_correction_applied": bool(report and report.ok),
            "vision_correction_message": origin_msg,
            "base_correction_xy_m": [base_dx, base_dy],
            "base_correction_distance_m": magnitude,
            "guarded_descent_m": guarded_descent,
        }
        return attempt_path, info

    def _apply_smooth_rejoin(
        self,
        prepared: GuardedProgramResult,
    ) -> tuple[Path | None, dict[str, Any]]:
        rejoin_path_str = prepared.rejoin_program
        if not rejoin_path_str:
            return None, {"smooth_rejoin_applied": False, "smooth_rejoin_reason": "no rejoin program path"}
        rejoin_path = resolve_workspace_path(rejoin_path_str)
        actions_jsonl = prepared.metadata.get("action_trace_path")
        if not actions_jsonl:
            # Best-effort: derive from source program path
            source_program = Path(prepared.source_program or "")
            actions_jsonl = source_program.with_suffix(".jsonl")
        actions_path = resolve_workspace_path(actions_jsonl) if actions_jsonl else None
        if actions_path is None or not Path(actions_path).exists():
            return rejoin_path, {
                "smooth_rejoin_applied": False,
                "smooth_rejoin_reason": f"action trace not found: {actions_jsonl}",
            }
        rejoin_after_close_steps = max(2, int(self.cfg.get("rejoin_after_close_steps", 12)))
        lines, final_joints, waypoints = self._smooth_rejoin_lines(Path(actions_path), rejoin_after_close_steps)
        rejoin_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        return rejoin_path, {
            "smooth_rejoin_applied": bool(waypoints),
            "smooth_rejoin_waypoint_count": len(waypoints),
            "smooth_rejoin_final_joints_rad": final_joints,
        }

    def _write_safe_height_adjust_program(self, direction: str, distance_m: float) -> Path:
        outdir = ensure_output_dir(self.cfg.get("output_dir", "outputs/agentic_exhibit/guarded_programs"))
        path = outdir / "latest_policy_actions_safe_height_adjust.prog"
        speed = float(self.servo_cfg.get("safe_height_adjust_speed", 0.08))
        lines = [
            "# Safe-height adjustment generated by multi_agent_ai",
            f"set_speed({speed:.3f})",
            f"moverelative({direction}, {float(distance_m):.6f})",
            "wait(0.100)",
        ]
        path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        return path

    def _adjust_to_safe_height(self, client: RobotProgramExecutorClient, prepared: GuardedProgramResult) -> tuple[bool, str]:
        pose, source = self._read_grasp_center_pose()
        if pose is None:
            return False, f"Cannot adjust safe height; {source}."
        safe_ok, message, _descent, extras = self._safe_height_status(pose)
        if safe_ok:
            return True, message

        cube_top_z = extras.get("cube_top_z_base_m")
        target_safe_z = extras.get("target_safe_z_m")
        current_z = extras.get("grasp_center_z_m")
        if cube_top_z is None or target_safe_z is None or current_z is None:
            return False, message
        delta = float(target_safe_z) - float(current_z)
        tolerance = float(self.servo_cfg.get("safe_height_tolerance_m", 0.012))
        if abs(delta) <= tolerance:
            return True, message
        max_adjust = float(self.servo_cfg.get("max_safe_height_adjust_m", 0.080))
        if abs(delta) > max_adjust:
            return False, (
                f"Safe-height correction {delta * 1000:+.1f}mm exceeds "
                f"max_safe_height_adjust_m={max_adjust:.3f}m."
            )

        adjust_path = self._write_safe_height_adjust_program("up" if delta > 0.0 else "down", abs(delta))
        result = client.execute_program(adjust_path, wait=True, timeout=float(self.servo_cfg.get("safe_height_adjust_timeout_s", 30.0)))
        if not result.ok:
            return False, f"Safe-height adjustment failed: {result.message}"

        pose_after, source_after = self._read_grasp_center_pose()
        if pose_after is None:
            return False, f"Safe-height adjustment ran but TF disappeared: {source_after}"
        safe_ok_after, message_after, _descent_after, _extras_after = self._safe_height_status(pose_after)
        return safe_ok_after, message_after

    @staticmethod
    def _append_assist_log(prepared: GuardedProgramResult, message: str) -> None:
        prepared.execution_log.append(f"autonomous_assist: {message}")

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------
    def refresh(self, prepared: GuardedProgramResult) -> GuardedProgramResult:
        """Run a fresh camera capture, rewrite the guarded attempt + rejoin in place."""
        report = self.compute_live_correction(prepared)
        if report.ok:
            _attempt_path, attempt_info = self._apply_correction_to_attempt(prepared, report)
        else:
            attempt_info = {
                "attempt_program": prepared.metadata.get("guarded_attempt_program"),
                "vision_correction_applied": False,
                "vision_correction_message": report.message,
                "base_correction_xy_m": [0.0, 0.0],
                "base_correction_distance_m": 0.0,
            }
        rejoin_path, rejoin_info = self._apply_smooth_rejoin(prepared)

        prepared.metadata.setdefault("vision_servo", {})
        prepared.metadata["vision_servo"].update(
            {
                "report": report.to_dict(),
                **attempt_info,
                **rejoin_info,
            }
        )
        prepared.metadata["auto_xy_applied_at_runtime"] = bool(report.ok)
        log_msg = (
            f"vision_servo: {attempt_info.get('vision_correction_message', 'no message')}"
        )
        prepared.execution_log.append(log_msg)
        if rejoin_info.get("smooth_rejoin_applied"):
            prepared.execution_log.append(
                f"vision_servo: smooth rejoin written with {rejoin_info.get('smooth_rejoin_waypoint_count', 0)} waypoints."
            )
        return prepared

    def execute_autonomous_assist(
        self,
        prepared: GuardedProgramResult,
        *,
        ros_domain_id: int = 77,
        allow_real_execution: bool = False,
    ) -> GuardedProgramResult:
        """Run the real safe-height assist sequence through the ROS program executor.

        Sequence:
        pregrasp .prog -> safe-height check/adjust -> live camera+TF correction
        -> guarded attempt -> gripper-state verification/retry -> smooth rejoin
        -> post-rejoin policy continuation.
        """
        if not allow_real_execution:
            prepared.status = "blocked"
            prepared.message = "Autonomous assist requires allow_real_execution=True."
            return prepared
        if not prepared.pregrasp_program or not prepared.guarded_grasp_program:
            prepared.status = "blocked"
            prepared.message = "Prepared guarded program is incomplete."
            return prepared

        client = RobotProgramExecutorClient(ros_domain_id=ros_domain_id)
        ready = client.wait_until_ready(timeout=float(self.servo_cfg.get("executor_ready_timeout_s", 45.0)))
        if not ready.ok:
            prepared.status = "blocked"
            prepared.message = ready.message
            self._append_assist_log(prepared, ready.output or ready.message)
            return prepared

        pre = client.execute_program(prepared.pregrasp_program, wait=True, timeout=float(self.cfg.get("pregrasp_timeout_s", 90.0)))
        self._append_assist_log(prepared, f"pregrasp: {pre.message}")
        if not pre.ok:
            prepared.status = "blocked"
            prepared.message = f"Pregrasp program failed: {pre.message}"
            return prepared

        max_retries = max(0, int(self.cfg.get("max_retries", 2)))
        require_gripper = bool(self.cfg.get("require_gripper_state_for_success", False))
        last_probe: dict[str, Any] | None = None

        for attempt_idx in range(max_retries + 1):
            safe_ok, safe_message = self._adjust_to_safe_height(client, prepared)
            self._append_assist_log(prepared, f"safe height attempt {attempt_idx + 1}: {safe_message}")
            if not safe_ok:
                prepared.status = "blocked"
                prepared.message = safe_message
                return prepared

            refreshed = self.refresh(prepared)
            prepared.metadata.update(refreshed.metadata)
            prepared.execution_log = refreshed.execution_log
            report = (prepared.metadata.get("vision_servo", {}) or {}).get("report", {}) or {}
            if not report.get("ok"):
                prepared.status = "blocked"
                prepared.message = report.get("message", "Vision correction failed at safe height.")
                return prepared

            attempt_program = (prepared.metadata.get("vision_servo", {}) or {}).get(
                "attempt_program",
                prepared.metadata.get("guarded_attempt_program"),
            )
            grasp = client.execute_program(
                attempt_program,
                wait=True,
                timeout=float(self.cfg.get("guarded_attempt_timeout_s", 60.0)),
            )
            self._append_assist_log(prepared, f"grasp attempt {attempt_idx + 1}: {grasp.message}")
            if not grasp.ok:
                prepared.status = "blocked"
                prepared.message = f"Guarded grasp attempt failed: {grasp.message}"
                return prepared

            last_probe = self.inspect_gripper_state()
            likely = last_probe.get("grasp_likely_successful")
            self._append_assist_log(prepared, f"gripper probe {attempt_idx + 1}: {last_probe.get('message', '')}")
            if likely is True or (likely is None and not require_gripper):
                break

            if attempt_idx >= max_retries:
                prepared.status = "blocked"
                prepared.message = last_probe.get("message", "Grasp verification failed.")
                prepared.metadata.setdefault("vision_servo", {})["last_gripper_probe"] = last_probe
                return prepared

            retry_path = prepared.retry_reset_program
            if retry_path:
                retry = client.execute_program(retry_path, wait=True, timeout=float(self.cfg.get("retry_reset_timeout_s", 30.0)))
                self._append_assist_log(prepared, f"retry reset {attempt_idx + 1}: {retry.message}")
                if not retry.ok:
                    prepared.status = "blocked"
                    prepared.message = f"Retry reset failed: {retry.message}"
                    return prepared

        prepared.metadata.setdefault("vision_servo", {})["last_gripper_probe"] = last_probe or {}

        if prepared.rejoin_program:
            rejoin = client.execute_program(prepared.rejoin_program, wait=True, timeout=float(self.cfg.get("rejoin_timeout_s", 60.0)))
            self._append_assist_log(prepared, f"rejoin: {rejoin.message}")
            if not rejoin.ok:
                prepared.status = "blocked"
                prepared.message = f"Smooth rejoin failed: {rejoin.message}"
                return prepared
        if prepared.postgrasp_program:
            post = client.execute_program(prepared.postgrasp_program, wait=True, timeout=float(self.cfg.get("postgrasp_timeout_s", 180.0)))
            self._append_assist_log(prepared, f"post-rejoin: {post.message}")
            if not post.ok:
                prepared.status = "blocked"
                prepared.message = f"Post-rejoin policy continuation failed: {post.message}"
                return prepared

        prepared.status = "pass"
        prepared.message = "Autonomous vision-servo grasp assist completed and rejoined the policy trajectory."
        prepared.metadata.setdefault("vision_servo", {})["autonomous_assist_completed"] = True
        return prepared

    def inspect_gripper_state(self) -> dict[str, Any]:
        """Best-effort gripper state probe; mirrors GuardedGraspRealExecutionAgent semantics."""
        likely, message = self.guarded.gripper_grasp_likely_successful()
        state = read_gripper_state_once(timeout_sec=float(self.cfg.get("tf_lookup_timeout_s", 2.0)))
        return {
            "grasp_likely_successful": likely,
            "message": message,
            "raw_state": state,
        }

    @staticmethod
    def write_correction_snapshot(out_path: str | Path, payload: dict[str, Any]) -> Path:
        path = resolve_workspace_path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the autonomous safe-height vision-servo grasp assist.")
    parser.add_argument(
        "--program",
        default="/workspace/ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog",
        help="Original exported policy .prog file.",
    )
    parser.add_argument(
        "--actions-jsonl",
        default="/workspace/outputs/latest_policy_actions.jsonl",
        help="Action trace JSONL used to generate smooth rejoin waypoints.",
    )
    parser.add_argument("--registry", default=None, help="Optional task registry YAML path.")
    parser.add_argument("--ros-domain-id", type=int, default=77)
    parser.add_argument(
        "--confirm-real",
        action="store_true",
        help="Required to execute real UR5 programs through the ROS program executor.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only regenerate guarded .prog files; do not execute the robot.",
    )
    args = parser.parse_args()

    guarded = GuardedGraspRealExecutionAgent(registry_path=args.registry)
    prepared = guarded.prepare(args.program, actions_jsonl=args.actions_jsonl)
    agent = VisionServoGraspAgent(registry_path=args.registry)
    if not args.prepare_only:
        prepared = agent.execute_autonomous_assist(
            prepared,
            ros_domain_id=int(args.ros_domain_id),
            allow_real_execution=bool(args.confirm_real),
        )
    print(json.dumps(prepared.to_dict(), indent=2))


if __name__ == "__main__":
    main()
