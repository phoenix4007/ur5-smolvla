from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


Intent = Literal["question", "robot_task", "unsupported"]
Status = Literal["pass", "fail", "blocked", "warning"]


@dataclass
class TaskSelection:
    intent: Intent
    text: str
    task_id: int | None = None
    label: str | None = None
    canonical_prompt: str | None = None
    checkpoint_path: str | None = None
    source_cube: str | None = None
    target_bin: str | None = None
    confidence: float = 0.0
    reason: str = ""
    answer: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SceneValidationResult:
    status: Status
    task_id: int | None
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    overlay_path: str | None = None
    snapshot_path: str | None = None
    layout_snapshot: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyRunResult:
    status: Status
    command: list[str] = field(default_factory=list)
    runtime_mode: str = "real"
    layout_source: str = "real"
    seed: int | None = None
    episode_count: int | None = None
    run_dir: str | None = None
    result_json: str | None = None
    video_path: str | None = None
    action_trace_path: str | None = None
    program_path: str | None = None
    success: bool = False
    total_reward: float = 0.0
    task_success_source: str | None = None
    task_verification: dict[str, Any] = field(default_factory=dict)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GuardedProgramResult:
    status: Status
    message: str
    source_program: str | None = None
    pregrasp_program: str | None = None
    guarded_grasp_program: str | None = None
    rejoin_program: str | None = None
    retry_reset_program: str | None = None
    postgrasp_program: str | None = None
    correction_m: tuple[float, float] = (0.0, 0.0)
    max_correction_m: float = 0.04
    metadata: dict[str, Any] = field(default_factory=dict)
    execution_log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def latest_file(root: str | Path, pattern: str) -> Path | None:
    base = Path(root)
    if not base.exists():
        return None
    candidates = [p for p in base.rglob(pattern) if p.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)
