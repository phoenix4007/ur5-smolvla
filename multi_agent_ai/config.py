from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = Path(__file__).with_name("task_registry.yaml")


def resolve_workspace_path(value: str | Path) -> Path:
    """Resolve /workspace paths when the repo is mounted elsewhere."""
    raw = str(value)
    if raw.startswith("/workspace/") and not Path("/workspace").exists():
        return REPO_ROOT / raw.removeprefix("/workspace/")
    if raw == "/workspace" and not Path("/workspace").exists():
        return REPO_ROOT
    return Path(raw).expanduser()


def workspace_str(value: str | Path) -> str:
    return str(resolve_workspace_path(value))


def load_yaml(path: str | Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


@dataclass(frozen=True)
class RuntimeConfig:
    registry_path: Path = DEFAULT_REGISTRY
    openai_model: str = os.environ.get("OPENAI_MODEL", "")
    openai_enabled: bool = bool(os.environ.get("OPENAI_API_KEY"))
    dry_run: bool = os.environ.get("AGENTIC_DRY_RUN", "false").lower() in {"1", "true", "yes"}


def ensure_output_dir(path: str | Path) -> Path:
    out = resolve_workspace_path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out
