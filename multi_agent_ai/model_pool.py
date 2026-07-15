from __future__ import annotations

import atexit
import json
import os
import re
import signal
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .agents import ExhibitHostTaskGroundingAgent
from .config import REPO_ROOT, resolve_workspace_path, workspace_str
from .policy_runner_tool import PolicyRunnerTool, _env_for_runner, _normalise_layout_source, _normalise_runtime_mode
from .schemas import PolicyRunResult, latest_file


READY_RE = re.compile(r"Episode\s+\d+/.+ready\.", re.IGNORECASE)
_SESSION_POOL_LOCK = threading.Lock()
_SESSION_POOLS: dict[str, "PersistentCheckpointPool"] = {}


def _stop_pool_quietly(pool: "PersistentCheckpointPool") -> None:
    try:
        pool.stop_all()
    except Exception:
        pass


def register_session_pool(session_id: str | None, pool: "PersistentCheckpointPool") -> list[str]:
    """Attach the GPU-resident pool to the active Streamlit browser session.

    A hard browser refresh creates a new Streamlit session while the server
    process keeps running. Without this registry, the old session can lose its
    Python state but leave checkpoint runner subprocesses resident on the GPU.
    The exhibit UI is a single-operator console, so a new browser session owns
    the pool and any older session pools are unloaded immediately.
    """

    if not session_id:
        return []

    stale: list[tuple[str, PersistentCheckpointPool]] = []
    with _SESSION_POOL_LOCK:
        existing = _SESSION_POOLS.get(session_id)
        if existing is not None and existing is not pool:
            stale.append((session_id, existing))
        for old_session_id, old_pool in list(_SESSION_POOLS.items()):
            if old_session_id != session_id and old_pool is not pool:
                stale.append((old_session_id, old_pool))
                _SESSION_POOLS.pop(old_session_id, None)
        _SESSION_POOLS[session_id] = pool

    stopped: list[str] = []
    for old_session_id, old_pool in stale:
        _stop_pool_quietly(old_pool)
        stopped.append(old_session_id)
    return stopped


def _stop_registered_pools_at_exit() -> None:
    with _SESSION_POOL_LOCK:
        pools = list(_SESSION_POOLS.values())
        _SESSION_POOLS.clear()
    for pool in pools:
        _stop_pool_quietly(pool)


atexit.register(_stop_registered_pools_at_exit)


@dataclass
class PersistentPolicyProcess:
    task_id: int
    command: list[str]
    config_key: tuple
    process: subprocess.Popen
    started_at: float
    logs: list[str] = field(default_factory=list)
    run_dir: str | None = None
    action_trace_path: str | None = None
    program_path: str | None = None
    ready: bool = False
    running: bool = False
    completed_count: int = 0
    last_error: str = ""
    wait_before_first_supported: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def alive(self) -> bool:
        return self.process.poll() is None

    def append_log(self, line: str) -> None:
        clean = line.rstrip()
        with self.lock:
            self.logs.append(clean)
            if len(self.logs) > 800:
                self.logs = self.logs[-800:]

            run_match = re.search(r"Run dir:\s*(.+)", clean)
            if run_match:
                self.run_dir = run_match.group(1).strip()

            lower = clean.lower()
            if READY_RE.search(clean) and "press enter" in lower:
                self.ready = True
                self.running = False
            elif "starting episode" in lower:
                self.ready = False
                self.running = True
            elif "exported .prog" in lower:
                self.completed_count += 1
                self.running = False
            elif "episode summary:" in lower and "exported .prog" not in lower:
                # Keep this as a fallback for commands without program export.
                self.running = False

    def recent_logs(self, start: int = 0) -> tuple[int, list[str]]:
        with self.lock:
            logs = list(self.logs[start:])
            return len(self.logs), logs

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "task_id": self.task_id,
                "pid": self.process.pid,
                "alive": self.alive(),
                "returncode": self.process.poll(),
                "ready": self.ready,
                "running": self.running,
                "completed_count": self.completed_count,
                "run_dir": self.run_dir,
                "action_trace_path": self.action_trace_path,
                "program_path": self.program_path,
                "last_error": self.last_error,
                "recent_log": self.logs[-1] if self.logs else "",
                "command": list(self.command),
                "wait_before_first_supported": bool(self.wait_before_first_supported),
            }


class PersistentCheckpointPool:
    """Keeps task 0 and task 2 SmolVLA checkpoints loaded for exhibit use.

    Each checkpoint lives in its own long-running runner process. The runner
    loads LIBERO, loads the selected policy on GPU, then waits for a newline
    before episode 1. The UI triggers the selected process by writing that
    newline, so the checkpoint does not unload after every visitor request.
    """

    POOL_VERSION = 7

    def __init__(self, registry_path=None) -> None:
        self.host = ExhibitHostTaskGroundingAgent(registry_path=registry_path)
        self.runner = PolicyRunnerTool(registry_path=registry_path)
        self.processes: dict[int, PersistentPolicyProcess] = {}
        self.pool_lock = threading.Lock()
        self._wait_before_first_supported: bool | None = None

    @staticmethod
    def supported_runtime(runtime_mode: str) -> bool:
        return _normalise_runtime_mode(runtime_mode) in {"real", "sim"}

    def _command(
        self,
        task_id: int,
        *,
        runtime_mode: str,
        layout_source: str,
        seed: int | None,
        device: str,
    ) -> tuple[list[str], tuple, str, str]:
        selection = self.host.select_task_by_id(task_id)
        mode = _normalise_runtime_mode(runtime_mode)
        layout = _normalise_layout_source(layout_source, mode, seed)
        wait_before_first_supported = self._runner_supports_wait_before_first_episode()
        action_trace_path, program_path = self._pool_output_paths(task_id)
        command = self.runner.build_command(
            selection,
            device=device,
            runtime_mode=mode,
            layout_source=layout,
            seed=seed,
            episode_count=0,
            episode_trigger="enter",
            save_mp4=True,
        )
        command = self._replace_flag_value(command, "--action-trace-path", action_trace_path)
        command = self._replace_flag_value(command, "--export-prog-path", program_path)
        if wait_before_first_supported:
            command.append("--wait-before-first-episode")
        # Seeded persistent runners accept a per-episode seed over stdin.
        # Keeping the preload config independent of the current seed prevents
        # unloading/reloading the checkpoint when the operator changes seeds in
        # the UI.
        config_seed = None if layout == "seed" else seed
        return (
            command,
            (mode, layout, config_seed, device, self._runner_signature(), wait_before_first_supported),
            action_trace_path,
            program_path,
        )

    @staticmethod
    def _replace_flag_value(command: list[str], flag: str, value: str) -> list[str]:
        updated = list(command)
        try:
            idx = updated.index(flag)
        except ValueError:
            updated.extend([flag, value])
            return updated
        if idx + 1 >= len(updated):
            updated.append(value)
        else:
            updated[idx + 1] = value
        return updated

    @staticmethod
    def _pool_output_paths(task_id: int) -> tuple[str, str]:
        base = f"/workspace/outputs/agentic_exhibit/model_pool/task{int(task_id)}"
        return (
            workspace_str(f"{base}/latest_policy_actions.jsonl"),
            workspace_str(f"{base}/latest_policy_actions.prog"),
        )

    def _runner_supports_wait_before_first_episode(self) -> bool:
        if self._wait_before_first_supported is not None:
            return bool(self._wait_before_first_supported)

        module = str(self.runner.cfg.get("module", "lerobot.scripts.lerobot_eval_smolvla"))
        source_path = REPO_ROOT / "lerobot" / "src" / Path(*module.split(".")).with_suffix(".py")
        try:
            if source_path.exists():
                text = source_path.read_text(encoding="utf-8", errors="ignore")
                self._wait_before_first_supported = "--wait-before-first-episode" in text
                return bool(self._wait_before_first_supported)
        except Exception:
            pass

        try:
            proc = subprocess.run(
                [str(self.runner.cfg.get("python", "python3")), "-m", module, "--help"],
                cwd=str(REPO_ROOT),
                env=_env_for_runner(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30,
                check=False,
            )
            self._wait_before_first_supported = "--wait-before-first-episode" in (proc.stdout or "")
        except Exception:
            self._wait_before_first_supported = False
        return bool(self._wait_before_first_supported)

    @staticmethod
    def _wait_before_first_arg_error(text: str) -> bool:
        lower = text.lower()
        return "--wait-before-first-episode" in lower and "unrecognized arguments" in lower

    @classmethod
    def _item_has_wait_before_first_arg_error(cls, item: PersistentPolicyProcess, exc: Exception | None = None) -> bool:
        _, logs = item.recent_logs(0)
        parts = list(logs[-80:])
        if exc is not None:
            parts.append(str(exc))
        snap = item.snapshot()
        if snap.get("last_error"):
            parts.append(str(snap["last_error"]))
        if snap.get("recent_log"):
            parts.append(str(snap["recent_log"]))
        return cls._wait_before_first_arg_error("\n".join(parts))

    def _restart_task_without_wait_before_first(
        self,
        item: PersistentPolicyProcess,
        *,
        runtime_mode: str,
        layout_source: str,
        seed: int | None,
        device: str,
        progress_callback: Callable[[str], None] | None = None,
    ) -> PersistentPolicyProcess:
        self._wait_before_first_supported = False
        if progress_callback is not None:
            progress_callback(
                "preload: runner does not support --wait-before-first-episode; "
                "restarting this checkpoint in compatible persistent mode."
            )
        self.stop_task(int(item.task_id))
        return self.start_task(
            int(item.task_id),
            runtime_mode=runtime_mode,
            layout_source=layout_source,
            seed=seed,
            device=device,
        )

    @staticmethod
    def _runner_signature() -> tuple[tuple[str, int], ...]:
        paths = [
            REPO_ROOT / "multi_agent_ai" / "task_registry.yaml",
            REPO_ROOT / "lerobot" / "src" / "lerobot" / "scripts" / "lerobot_eval_smolvla.py",
            REPO_ROOT / "lerobot" / "src" / "lerobot" / "scripts" / "lerobot_eval_smolvla_gazebo.py",
            REPO_ROOT / "lerobot" / "src" / "lerobot" / "scripts" / "lerobot_sync_tabletop_digital_twin.py",
        ]
        signature: list[tuple[str, int]] = []
        for path in paths:
            try:
                signature.append((str(path.relative_to(REPO_ROOT)), int(path.stat().st_mtime_ns)))
            except Exception:
                signature.append((str(path), 0))
        return tuple(signature)

    def _reader(self, item: PersistentPolicyProcess) -> None:
        assert item.process.stdout is not None
        try:
            for line in item.process.stdout:
                item.append_log(line)
        except Exception as exc:
            with item.lock:
                item.last_error = str(exc)
        finally:
            rc = item.process.poll()
            with item.lock:
                item.ready = False
                item.running = False
                if rc not in (None, 0) and not item.last_error:
                    item.last_error = f"Runner exited with return code {rc}."

    def start_task(
        self,
        task_id: int,
        *,
        runtime_mode: str,
        layout_source: str,
        seed: int | None,
        device: str,
    ) -> PersistentPolicyProcess:
        mode = _normalise_runtime_mode(runtime_mode)
        if not self.supported_runtime(mode):
            raise ValueError("Persistent checkpoint preload is only supported for LIBERO sim and real rollout modes.")

        command, config_key, action_trace_path, program_path = self._command(
            int(task_id),
            runtime_mode=mode,
            layout_source=layout_source,
            seed=seed,
            device=device,
        )
        with self.pool_lock:
            existing = self.processes.get(int(task_id))
            if existing is not None and existing.alive() and existing.config_key == config_key:
                return existing
            if existing is not None:
                self.stop_task(int(task_id))

            proc = subprocess.Popen(
                command,
                cwd=str(REPO_ROOT),
                env=_env_for_runner(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=(os.name == "posix"),
            )
            item = PersistentPolicyProcess(
                task_id=int(task_id),
                command=command,
                config_key=config_key,
                process=proc,
                started_at=time.time(),
                action_trace_path=action_trace_path,
                program_path=program_path,
                wait_before_first_supported=bool(config_key[-1]),
            )
            thread = threading.Thread(target=self._reader, args=(item,), daemon=True)
            thread.start()
            self.processes[int(task_id)] = item
            return item

    def start_all(
        self,
        *,
        runtime_mode: str,
        layout_source: str,
        seed: int | None,
        device: str,
        task_ids: tuple[int, int] = (0, 2),
    ) -> list[PersistentPolicyProcess]:
        return [
            self.start_task(
                task_id,
                runtime_mode=runtime_mode,
                layout_source=layout_source,
                seed=seed,
                device=device,
            )
            for task_id in task_ids
        ]

    def preload_all(
        self,
        *,
        runtime_mode: str,
        layout_source: str,
        seed: int | None,
        device: str,
        task_ids: tuple[int, int] = (0, 2),
        timeout_sec: float = 900.0,
        progress_callback: Callable[[str], None] | None = None,
    ) -> list[dict]:
        items = self.start_all(
            runtime_mode=runtime_mode,
            layout_source=layout_source,
            seed=seed,
            device=device,
            task_ids=task_ids,
        )
        deadline = time.time() + float(timeout_sec)
        for item in items:
            remaining = max(5.0, deadline - time.time())
            while True:
                try:
                    self._wait_until_ready(
                        item,
                        timeout_sec=remaining,
                        progress_callback=progress_callback,
                    )
                    break
                except RuntimeError as exc:
                    if item.wait_before_first_supported and self._item_has_wait_before_first_arg_error(item, exc):
                        item = self._restart_task_without_wait_before_first(
                            item,
                            runtime_mode=runtime_mode,
                            layout_source=layout_source,
                            seed=seed,
                            device=device,
                            progress_callback=progress_callback,
                        )
                        remaining = max(5.0, deadline - time.time())
                        continue
                    raise
        return self.status()

    def stop_task(self, task_id: int) -> None:
        item = self.processes.get(int(task_id))
        if item is None:
            return
        if item.alive():
            self._terminate_process_tree(item.process)
            try:
                item.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self._kill_process_tree(item.process)
                item.process.wait(timeout=5)

    def stop_all(self) -> None:
        for task_id in list(self.processes.keys()):
            self.stop_task(task_id)
        self.processes.clear()

    @staticmethod
    def _terminate_process_tree(process: subprocess.Popen) -> None:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGTERM)
                return
            except ProcessLookupError:
                return
            except Exception:
                pass
        try:
            process.terminate()
        except ProcessLookupError:
            pass

    @staticmethod
    def _kill_process_tree(process: subprocess.Popen) -> None:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
                return
            except ProcessLookupError:
                return
            except Exception:
                pass
        try:
            process.kill()
        except ProcessLookupError:
            pass

    def status(self) -> list[dict]:
        return [self.processes[task_id].snapshot() for task_id in sorted(self.processes)]

    def ready(self, task_id: int) -> bool:
        item = self.processes.get(int(task_id))
        return bool(item and item.alive() and item.ready)

    def _wait_until_ready(
        self,
        item: PersistentPolicyProcess,
        *,
        timeout_sec: float,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        deadline = time.time() + timeout_sec
        cursor = 0
        while time.time() < deadline:
            cursor, logs = item.recent_logs(cursor)
            if progress_callback is not None:
                for line in logs:
                    progress_callback(f"preload task {item.task_id}: {line}")
            snap = item.snapshot()
            if not snap["alive"]:
                _, all_logs = item.recent_logs(0)
                tail = "\n".join(all_logs[-12:])
                message = snap["last_error"] or f"Task {item.task_id} preload runner exited."
                if tail:
                    message = f"{message}\n{tail}"
                raise RuntimeError(message)
            if snap["ready"]:
                return
            time.sleep(0.25)
        raise TimeoutError(f"Task {item.task_id} checkpoint did not reach ready state within {timeout_sec:.0f}s.")

    def _publish_latest_outputs(self, item: PersistentPolicyProcess) -> None:
        targets = [
            (
                item.action_trace_path,
                self.runner.cfg.get("action_trace_path", "outputs/agentic_exhibit/latest_policy_actions.jsonl"),
                "action trace",
            ),
            (
                item.program_path,
                self.runner.cfg.get("export_prog_path", "ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog"),
                "program",
            ),
        ]
        for source_value, target_value, label in targets:
            if not source_value:
                continue
            source = resolve_workspace_path(source_value)
            target = resolve_workspace_path(target_value)
            if not source.exists():
                with item.lock:
                    item.last_error = f"Completed rollout but selected-task {label} is missing: {source}"
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                if source.resolve() != target.resolve():
                    shutil.copy2(source, target)
            except Exception as exc:
                with item.lock:
                    item.last_error = f"Could not publish latest {label}: {exc}"
                raise

    def _build_result(
        self,
        item: PersistentPolicyProcess,
        *,
        runtime_mode: str,
        layout_source: str,
        seed: int | None,
    ) -> PolicyRunResult:
        mode, layout, _seed, _device = item.config_key[:4]
        run_dir = resolve_workspace_path(item.run_dir) if item.run_dir else None
        result_path, summary = self.runner._latest_episode_summary(run_dir)
        reward = self.runner._reward_from_summary(summary)
        result_mode = _normalise_runtime_mode(runtime_mode or mode)

        video_path = self.runner._video_from_outputs(mode, summary, run_dir)
        program_path = resolve_workspace_path(
            self.runner.cfg.get("export_prog_path", "ros2_ws/src/ur5_curobo_control/programs/latest_policy_actions.prog")
        )
        action_trace = resolve_workspace_path(
            self.runner.cfg.get("action_trace_path", "outputs/agentic_exhibit/latest_policy_actions.jsonl")
        )
        success, success_source, verification = self.runner._success_from_summary(
            summary,
            mode=result_mode,
            returncode=0 if item.alive() else int(item.process.poll() or 0),
        )
        result_layout = _normalise_layout_source(layout_source or layout, result_mode, seed)
        display_command = list(item.command)
        if result_layout == "seed" and seed is not None:
            display_command = self._replace_flag_value(display_command, "--seed", str(int(seed)))
        missing_artifacts = []
        if success:
            if not action_trace.exists():
                missing_artifacts.append(f"action trace missing: {action_trace}")
            if not program_path.exists():
                missing_artifacts.append(f".prog missing: {program_path}")
        status = "pass" if success and not missing_artifacts else "fail"
        if success:
            if missing_artifacts:
                message = "Policy task was verified, but export artifacts are missing: " + "; ".join(missing_artifacts)
            elif success_source == "final_geometry":
                message = str(verification.get("message", "") or "").strip()
                if not message:
                    message = "Preloaded policy episode accepted by final cube-in-bin geometry check."
            else:
                message = "Policy rollout succeeded from preloaded checkpoint."
        else:
            message = "Preloaded policy episode completed without verified task success."
        return PolicyRunResult(
            status=status,
            command=display_command,
            runtime_mode=result_mode,
            layout_source=result_layout,
            seed=seed,
            episode_count=0,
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

    def run_task(
        self,
        task_id: int,
        *,
        runtime_mode: str,
        layout_source: str,
        seed: int | None,
        device: str,
        ready_timeout_sec: float = 300.0,
        run_timeout_sec: float = 900.0,
        progress_callback: Callable[[str], None] | None = None,
    ) -> PolicyRunResult:
        item = self.start_task(
            int(task_id),
            runtime_mode=runtime_mode,
            layout_source=layout_source,
            seed=seed,
            device=device,
        )
        try:
            self._wait_until_ready(item, timeout_sec=ready_timeout_sec, progress_callback=progress_callback)
        except RuntimeError as exc:
            if item.wait_before_first_supported and self._item_has_wait_before_first_arg_error(item, exc):
                item = self._restart_task_without_wait_before_first(
                    item,
                    runtime_mode=runtime_mode,
                    layout_source=layout_source,
                    seed=seed,
                    device=device,
                    progress_callback=progress_callback,
                )
                self._wait_until_ready(item, timeout_sec=ready_timeout_sec, progress_callback=progress_callback)
            else:
                raise

        with item.lock:
            start_completed = int(item.completed_count)
            log_cursor = len(item.logs)
        if item.process.stdin is None:
            raise RuntimeError(f"Task {task_id} preload runner has no stdin pipe.")
        trigger_layout = _normalise_layout_source(layout_source, _normalise_runtime_mode(runtime_mode), seed)
        trigger_line = f"seed={int(seed)}\n" if trigger_layout == "seed" and seed is not None else "\n"
        item.process.stdin.write(trigger_line)
        item.process.stdin.flush()

        deadline = time.time() + run_timeout_sec
        while time.time() < deadline:
            log_cursor, logs = item.recent_logs(log_cursor)
            if progress_callback is not None:
                for line in logs:
                    progress_callback(line)
            snap = item.snapshot()
            if not snap["alive"]:
                raise RuntimeError(snap["last_error"] or f"Task {task_id} runner exited during rollout.")
            if int(snap["completed_count"]) > start_completed:
                self._publish_latest_outputs(item)
                return self._build_result(item, runtime_mode=runtime_mode, layout_source=layout_source, seed=seed)
            time.sleep(0.25)
        raise TimeoutError(f"Task {task_id} preloaded rollout did not finish within {run_timeout_sec:.0f}s.")
