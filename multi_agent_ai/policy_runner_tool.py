from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from .config import REPO_ROOT, load_yaml, resolve_workspace_path, workspace_str
from .schemas import PolicyRunResult, TaskSelection, latest_file


def _env_for_runner() -> dict[str, str]:
    env = os.environ.copy()
    pieces = [
        str(REPO_ROOT / "sim_libero" / "lerobot-libero"),
        str(REPO_ROOT / "lerobot" / "src"),
    ]
    current = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = ":".join(pieces + ([current] if current else []))
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("LIBERO_CONFIG_PATH", workspace_str("/workspace/sim_libero/lerobot-libero/.libero"))
    return env


def _normalise_runtime_mode(runtime_mode: str | None) -> str:
    mode = (runtime_mode or "real").strip().lower()
    if mode not in {"real", "gazebo", "sim"}:
        raise ValueError(f"Unsupported runtime mode: {runtime_mode}")
    return mode


def _normalise_layout_source(layout_source: str | None, runtime_mode: str, seed: int | None = None) -> str:
    raw = (layout_source or "").strip().lower().replace("-", "_")
    if raw in {"digital_twin", "real_camera", "camera", "real"}:
        return "real"
    if raw in {"seed", "seeded", "sim_seed"}:
        return "seed"
    if runtime_mode == "real":
        return "real"
    return "seed" if seed is not None else "seed"


class PolicyRunnerTool:
    """Wrapper around the SmolVLA evaluators."""

    def __init__(self, registry_path=None) -> None:
        self.registry = load_yaml(registry_path) if registry_path else load_yaml()
        self.cfg = dict(self.registry.get("policy_runner", {}))

    def _mode_cfg(self, runtime_mode: str) -> dict:
        mode = _normalise_runtime_mode(runtime_mode)
        return dict(self.registry.get("runtime_modes", {}).get(mode, {}))

    @staticmethod
    def _checkpoint_step(selection: TaskSelection) -> str:
        path = Path(str(selection.checkpoint_path or ""))
        for part in reversed(path.parts):
            if part.isdigit():
                return part
        return "latest"

    def requires_scene_validation(self, runtime_mode: str | None = "real", layout_source: str | None = None) -> bool:
        mode = _normalise_runtime_mode(runtime_mode)
        layout = _normalise_layout_source(layout_source, mode)
        if layout == "real":
            return True
        mode_cfg = self._mode_cfg(mode)
        return bool(mode_cfg.get("requires_scene_validation", mode == "real"))

    @staticmethod
    def _episode_defaults(layout_source: str, episode_count: int | None, episode_trigger: str | None) -> tuple[int, str]:
        if episode_count is None:
            episode_count = 0 if layout_source == "real" else 1
        if episode_trigger is None:
            episode_trigger = "enter" if int(episode_count) == 0 or layout_source == "real" else "none"
        return int(episode_count), str(episode_trigger)

    def _smolvla_eval_command(
        self,
        selection: TaskSelection,
        *,
        device: str | None = None,
        runtime_mode: str = "real",
        layout_source: str = "real",
        seed: int | None = None,
        episode_count: int | None = None,
        episode_trigger: str | None = None,
        save_mp4: bool = True,
    ) -> list[str]:
        if selection.task_id is None or not selection.checkpoint_path or not selection.canonical_prompt:
            raise ValueError("TaskSelection must contain task_id, checkpoint_path, and canonical_prompt.")
        mode_cfg = self._mode_cfg(runtime_mode)
        checkpoint = resolve_workspace_path(selection.checkpoint_path)
        if runtime_mode == "real":
            template = str(self.cfg.get("real_outdir_template", "/workspace/outputs/eval_kaggle_task{task_id}_real/{checkpoint_step}"))
            outdir_value = template.format(task_id=selection.task_id, checkpoint_step=self._checkpoint_step(selection))
        elif runtime_mode == "sim":
            outdir_value = self.cfg.get("sim_outdir", "outputs/agentic_exhibit/sim_runs")
        else:
            outdir_value = self.cfg.get("outdir", "outputs/agentic_exhibit/policy_runs")
        outdir = workspace_str(outdir_value)
        action_trace = workspace_str(self.cfg.get("action_trace_path", "outputs/agentic_exhibit/latest_policy_actions.jsonl"))
        export_prog = workspace_str(
            self.cfg.get("export_prog_path", "ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog")
        )
        layout_snapshot_json = workspace_str(
            self.registry.get("scene_validation", {}).get(
                "snapshot_path",
                "outputs/agentic_exhibit/latest_layout_snapshot.json",
            )
        )
        episode_count, episode_trigger = self._episode_defaults(layout_source, episode_count, episode_trigger)
        command = [
            str(self.cfg.get("python", "python3")),
            "-m",
            str(self.cfg.get("module", "lerobot.scripts.lerobot_eval_smolvla")),
            "--policy-path",
            str(checkpoint),
            "--env-type",
            "libero",
            "--libero-suite",
            str(self.registry.get("project", {}).get("suite", "libero_ur5_cube_sorting")),
            "--libero-task-id",
            str(selection.task_id),
            "--camera-name",
            "agentview_image,robot0_eye_in_hand_image",
            "--observation-width",
            "256",
            "--observation-height",
            "256",
            "--robot",
            "UR5e",
            "--init-states",
            "false",
            "--control-mode",
            "relative",
            "--fps",
            "10",
            "--episode-length",
            str(int(self.cfg.get("episode_length", 220))),
            "--max-steps",
            str(int(self.cfg.get("max_steps", 220))),
            "--device",
            str(device or self.cfg.get("device", "cuda")),
            "--outdir",
            outdir,
            "--run-name",
            "real_layout_session" if runtime_mode == "real" else f"{mode_cfg.get('run_name_prefix', 'agentic_sim_task')}{selection.task_id}",
            "--print-every",
            "25",
        ]
        if save_mp4:
            command.extend([
            "--record-video",
            "--video-camera",
            "agentview_image",
            "--video-fps",
            "10",
            "--video-rotate",
            "180",
            ])
        command.extend([
            "--collector-warmup-steps",
            "1",
            "--collector-warmup-gripper-cmd",
            "-1.0",
            "--collector-layout-source",
            layout_source,
            "--prompt",
            selection.canonical_prompt,
            "--episode-count",
            str(episode_count),
            "--action-trace-path",
            action_trace,
            "--export-prog",
            "--export-prog-path",
            export_prog,
            "--export-prog-step-time",
            "0.1",
            "--episode-trigger",
            episode_trigger,
        ])
        use_layout_snapshot = bool(self.cfg.get("use_layout_snapshot_json", False))
        if layout_source == "real" and use_layout_snapshot:
            command.extend(["--layout-snapshot-json", layout_snapshot_json])
        if seed is not None:
            command.extend(["--seed", str(int(seed))])
        return command

    def _gazebo_command(
        self,
        selection: TaskSelection,
        *,
        device: str | None = None,
        layout_source: str = "seed",
        seed: int | None = None,
        episode_count: int | None = None,
        episode_trigger: str | None = None,
        save_mp4: bool = True,
    ) -> list[str]:
        if selection.task_id is None or not selection.checkpoint_path or not selection.canonical_prompt:
            raise ValueError("TaskSelection must contain task_id, checkpoint_path, and canonical_prompt.")
        mode_cfg = self._mode_cfg("gazebo")
        checkpoint = resolve_workspace_path(selection.checkpoint_path)
        script = resolve_workspace_path(self.cfg.get("gazebo_script", "lerobot/src/lerobot/scripts/lerobot_eval_smolvla_gazebo.py"))
        outdir = workspace_str(self.cfg.get("gazebo_outdir", "outputs/agentic_exhibit/gazebo_runs"))
        action_trace = workspace_str(self.cfg.get("action_trace_path", "outputs/agentic_exhibit/latest_policy_actions.jsonl"))
        export_prog = workspace_str(
            self.cfg.get("export_prog_path", "ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog")
        )
        layout_snapshot_json = workspace_str(
            self.registry.get("scene_validation", {}).get(
                "snapshot_path",
                "outputs/agentic_exhibit/latest_layout_snapshot.json",
            )
        )
        episode_count, episode_trigger = self._episode_defaults(layout_source, episode_count, episode_trigger)
        runner_cmd = [
            str(self.cfg.get("python", "python3")),
            str(script),
            "--policy-path",
            str(checkpoint),
            "--libero-suite",
            str(self.registry.get("project", {}).get("suite", "libero_ur5_cube_sorting")),
            "--libero-task-id",
            str(selection.task_id),
            "--camera-name",
            "agentview_image,robot0_eye_in_hand_image",
            "--robot",
            "UR5e",
            "--init-states",
            "false",
            "--control-mode",
            "relative",
            "--fps",
            "10",
            "--observation-width",
            "256",
            "--observation-height",
            "256",
            "--episode-length",
            str(int(self.cfg.get("episode_length", 220))),
            "--max-steps",
            str(int(self.cfg.get("max_steps", 220))),
            "--device",
            str(device or self.cfg.get("device", "cuda")),
            "--outdir",
            outdir,
            "--run-name",
            f"{mode_cfg.get('run_name_prefix', 'agentic_gazebo_task')}{selection.task_id}",
            "--print-every",
            "25",
            "--ros-domain-id",
            str(int(mode_cfg.get("ros_domain_id", 11))),
            "--gazebo-gui",
            str(mode_cfg.get("gazebo_gui", "false")),
            "--gazebo-headless",
            str(mode_cfg.get("gazebo_headless", "true")),
            "--keep-launched-gazebo",
            "--no-restart-gazebo",
            "--collector-layout-source",
            layout_source,
            "--collector-layout-rand",
            "true",
            "--prompt",
            selection.canonical_prompt,
            "--episode-count",
            str(episode_count),
            "--episode-trigger",
            episode_trigger,
            "--action-trace-path",
            action_trace,
            "--export-prog",
            "--export-prog-path",
            export_prog,
            "--export-prog-step-time",
            "0.1",
        ]
        use_layout_snapshot = bool(self.cfg.get("use_layout_snapshot_json", False))
        if layout_source == "real" and use_layout_snapshot:
            runner_cmd.extend(["--layout-snapshot-json", layout_snapshot_json])
        if save_mp4:
            runner_cmd.extend(["--record-video", "--record-gazebo-video", "--record-comparison-video"])
        else:
            runner_cmd.extend(["--no-record-video", "--no-record-gazebo-video", "--no-record-comparison-video"])
        if seed is not None:
            runner_cmd.extend(["--seed", str(int(seed))])

        ros_setup = resolve_workspace_path("/workspace/ros2_ws/install/setup.bash")
        shell_parts = [
            "source /opt/ros/humble/setup.bash",
            f"source {shlex.quote(str(ros_setup))}",
            f"export ROS_DOMAIN_ID={int(mode_cfg.get('ros_domain_id', 11))}",
            "cd /workspace" if Path("/workspace").exists() else f"cd {shlex.quote(str(REPO_ROOT))}",
            shlex.join(runner_cmd),
        ]
        return ["/bin/bash", "-lc", " && ".join(shell_parts)]

    def build_command(
        self,
        selection: TaskSelection,
        *,
        device: str | None = None,
        runtime_mode: str | None = "real",
        layout_source: str | None = None,
        seed: int | None = None,
        episode_count: int | None = None,
        episode_trigger: str | None = None,
        save_mp4: bool = True,
    ) -> list[str]:
        mode = _normalise_runtime_mode(runtime_mode)
        layout = _normalise_layout_source(layout_source, mode, seed)
        if mode == "gazebo":
            return self._gazebo_command(
                selection,
                device=device,
                layout_source=layout,
                seed=seed,
                episode_count=episode_count,
                episode_trigger=episode_trigger,
                save_mp4=save_mp4,
            )
        return self._smolvla_eval_command(
            selection,
            device=device,
            runtime_mode=mode,
            layout_source=layout,
            seed=seed,
            episode_count=episode_count,
            episode_trigger=episode_trigger,
            save_mp4=save_mp4,
        )

    @staticmethod
    def _parse_run_dir(output: str) -> str | None:
        match = re.search(r"Run dir:\s*(.+)", output)
        if match:
            return match.group(1).strip()
        return None

    @staticmethod
    def _load_json(path: Path | None) -> dict[str, Any]:
        if path is None:
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    @staticmethod
    def _latest_episode_summary(run_dir: Path | None) -> tuple[Path | None, dict[str, Any]]:
        if run_dir is None:
            return None, {}
        result_path = latest_file(run_dir, "result.json")
        if result_path is not None:
            return result_path, PolicyRunnerTool._load_json(result_path)
        episodes_path = run_dir / "episodes.jsonl"
        if episodes_path.exists():
            last_line = ""
            try:
                for line in episodes_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        last_line = line.strip()
                if last_line:
                    return episodes_path, json.loads(last_line)
            except Exception:
                return episodes_path, {}
        return None, {}

    @staticmethod
    def _reward_from_summary(summary: Mapping[str, Any]) -> float:
        total_reward = summary.get("total_reward")
        if isinstance(total_reward, list) and total_reward:
            return float(total_reward[0])
        if total_reward is not None:
            try:
                return float(total_reward)
            except Exception:
                return 0.0
        return 0.0

    @staticmethod
    def _success_from_summary(summary: Mapping[str, Any], *, mode: str, returncode: int) -> tuple[bool, str | None, dict[str, Any]]:
        task_outcome = summary.get("task_outcome")
        if isinstance(task_outcome, Mapping) and "success" in task_outcome:
            return bool(task_outcome.get("success")), str(task_outcome.get("source", "task_outcome")), dict(task_outcome)
        if "task_success" in summary:
            return bool(summary.get("task_success")), str(summary.get("task_success_source", "task_success")), {}
        reward = PolicyRunnerTool._reward_from_summary(summary)
        if mode in {"real", "sim"}:
            return reward > 0.0, "total_reward" if reward > 0.0 else "none", {}
        return returncode == 0, "returncode" if returncode == 0 else "none", {}

    @staticmethod
    def _policy_message(status: str, returncode: int, success_source: str | None, verification: Mapping[str, Any]) -> str:
        if status == "pass":
            if success_source == "final_geometry":
                msg = str(verification.get("message", "") or "").strip()
                return msg or "Policy rollout accepted by final cube-in-bin geometry check."
            return "Policy rollout succeeded."
        return f"Policy rollout did not pass. Return code={returncode}."

    def _run_dir_candidates(self, runtime_mode: str, selection: TaskSelection, started: float) -> list[Path]:
        if runtime_mode == "gazebo":
            outdir = resolve_workspace_path(self.cfg.get("gazebo_outdir", "outputs/agentic_exhibit/gazebo_runs"))
            glob_pattern = f"{self._mode_cfg('gazebo').get('run_name_prefix', 'agentic_gazebo_task')}{selection.task_id}_*"
        elif runtime_mode == "sim":
            outdir = resolve_workspace_path(self.cfg.get("sim_outdir", "outputs/agentic_exhibit/sim_runs"))
            glob_pattern = f"{self._mode_cfg('sim').get('run_name_prefix', 'agentic_sim_task')}{selection.task_id}_*"
        else:
            template = str(self.cfg.get("real_outdir_template", "/workspace/outputs/eval_kaggle_task{task_id}_real/{checkpoint_step}"))
            outdir = resolve_workspace_path(template.format(task_id=selection.task_id, checkpoint_step=self._checkpoint_step(selection)))
            glob_pattern = "real_layout_session_*"
        return [
            p
            for p in outdir.glob(glob_pattern)
            if p.is_dir() and p.stat().st_mtime >= started - 2
        ]

    @staticmethod
    def _video_from_outputs(runtime_mode: str, summary: dict, run_dir: Path | None) -> str | None:
        for key in ["video_path", "comparison_video_path", "gazebo_video_path", "libero_video_path"]:
            raw = summary.get(key)
            if raw:
                return str(resolve_workspace_path(raw))
        if run_dir is None:
            return None
        patterns = (
            ["comparison_rollout.mp4", "gazebo_rollout.mp4", "libero_rollout.mp4", "rollout.mp4"]
            if runtime_mode == "gazebo"
            else ["rollout.mp4", "libero_rollout.mp4"]
        )
        for pattern in patterns:
            candidate = latest_file(run_dir, pattern)
            if candidate:
                return str(candidate)
        return None

    def run(
        self,
        selection: TaskSelection,
        *,
        dry_run: bool = False,
        device: str | None = None,
        runtime_mode: str | None = "real",
        layout_source: str | None = None,
        seed: int | None = None,
        episode_count: int | None = None,
        episode_trigger: str | None = None,
        save_mp4: bool = True,
        progress_callback: Callable[[str], None] | None = None,
    ) -> PolicyRunResult:
        mode = _normalise_runtime_mode(runtime_mode)
        layout = _normalise_layout_source(layout_source, mode, seed)
        episode_count_value, _episode_trigger_value = self._episode_defaults(layout, episode_count, episode_trigger)
        command = self.build_command(
            selection,
            device=device,
            runtime_mode=mode,
            layout_source=layout,
            seed=seed,
            episode_count=episode_count,
            episode_trigger=episode_trigger,
            save_mp4=save_mp4,
        )
        checkpoint = resolve_workspace_path(selection.checkpoint_path or "")
        if not checkpoint.exists():
            return PolicyRunResult(
                status="blocked",
                command=command,
                runtime_mode=mode,
                layout_source=layout,
                seed=seed,
                episode_count=episode_count_value,
                message=f"Checkpoint does not exist: {checkpoint}",
            )
        if dry_run:
            return PolicyRunResult(
                status="blocked",
                command=command,
                runtime_mode=mode,
                layout_source=layout,
                seed=seed,
                episode_count=episode_count_value,
                message="Dry run: policy command was not executed.",
            )

        started = time.time()
        proc = subprocess.Popen(
            command,
            cwd=str(REPO_ROOT),
            env=_env_for_runner(),
            stdin=subprocess.DEVNULL,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        output_lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            output_lines.append(line)
            if progress_callback is not None:
                progress_callback(line.rstrip())
        returncode = proc.wait()
        output = "".join(output_lines)
        run_dir_text = self._parse_run_dir(output)
        run_dir = resolve_workspace_path(run_dir_text) if run_dir_text else None
        if run_dir is None or not run_dir.exists():
            candidates = self._run_dir_candidates(mode, selection, started)
            run_dir = max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None

        result_path, summary = self._latest_episode_summary(run_dir)
        if result_path is None and run_dir is not None:
            result_path = latest_file(run_dir, "run_meta.json")
            summary = self._load_json(result_path)
        reward = self._reward_from_summary(summary)
        success, success_source, verification = self._success_from_summary(summary, mode=mode, returncode=returncode)
        video_path = self._video_from_outputs(mode, summary, run_dir)
        program_path = resolve_workspace_path(
            self.cfg.get("export_prog_path", "ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog")
        )
        action_trace = resolve_workspace_path(self.cfg.get("action_trace_path", "outputs/agentic_exhibit/latest_policy_actions.jsonl"))
        missing_artifacts = []
        if returncode == 0 and success:
            if not action_trace.exists():
                missing_artifacts.append(f"action trace missing: {action_trace}")
            if not program_path.exists():
                missing_artifacts.append(f".prog missing: {program_path}")
        status = "pass" if returncode == 0 and success and not missing_artifacts else "fail"
        if missing_artifacts:
            message = "Policy task was verified, but export artifacts are missing: " + "; ".join(missing_artifacts)
        else:
            message = self._policy_message(status, returncode, success_source, verification)
        return PolicyRunResult(
            status=status,
            command=command,
            runtime_mode=mode,
            layout_source=layout,
            seed=seed,
            episode_count=episode_count_value,
            run_dir=str(run_dir) if run_dir else None,
            result_json=str(result_path) if result_path else None,
            video_path=video_path,
            action_trace_path=str(action_trace),
            program_path=str(program_path),
            success=success,
            total_reward=reward,
            task_success_source=success_source,
            task_verification=verification,
            message=message,
        )
