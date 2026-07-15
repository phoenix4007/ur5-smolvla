"""
dataset_pusher.py

Pushes a local LeRobotDataset to HF Hub.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo, get_token




def get_dataset_codebase_version(local_path: Path) -> str | None:
    info_path = local_path / "meta" / "info.json"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    version = info.get("codebase_version")
    return version if isinstance(version, str) and version else None


def validate_dataset_structure(local_path: Path) -> None:
    required = ["meta/info.json", "data", "videos"]
    missing = [item for item in required if not (local_path / item).exists()]
    if missing:
        raise ValueError(
            f"Not a valid LeRobotDataset at {local_path}.\n"
            f"Missing: {missing}\n"
            "Expected subdirs: meta/, data/, videos/"
        )

    parquet_files = list(local_path.rglob("*.parquet"))
    mp4_files = list(local_path.rglob("*.mp4"))
    print(f"  Found {len(parquet_files)} parquet files, {len(mp4_files)} mp4 files")

    if not parquet_files:
        raise ValueError("Dataset has no parquet files. No episodes recorded yet.")


def push_dataset(local_path: Path, repo_id: str, private: bool = True) -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise EnvironmentError(
            "Hugging Face auth is missing locally. Set HF_TOKEN in the shell or "
            "lerobot-remote/.env, or run 'hf auth login' in this container."
        )

    local_path = Path(local_path).expanduser().resolve()
    print(f"  Dataset path: {local_path}")

    validate_dataset_structure(local_path)

    api = HfApi(token=token)
    create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        token=token,
        exist_ok=True,
        private=private,
    )
    print(f"  Uploading to: https://huggingface.co/datasets/{repo_id}")
    print("  Only new or changed files will be uploaded.")

    api.upload_folder(
        folder_path=str(local_path),
        repo_id=repo_id,
        repo_type="dataset",
        token=token,
        commit_message="Auto-push from local Kaggle bridge",
        ignore_patterns=["*.pyc", "__pycache__", ".git", "*.tmp", ".DS_Store"],
    )

    version_tag = get_dataset_codebase_version(local_path)
    if version_tag:
        try:
            api.delete_tag(repo_id=repo_id, tag=version_tag, repo_type="dataset")
        except Exception:
            pass
        api.create_tag(repo_id=repo_id, tag=version_tag, repo_type="dataset")
        print(f"  Tagged dataset repo with: {version_tag}")
    else:
        print("  Warning: meta/info.json has no codebase_version; skipped dataset tag creation.")

    print(f"  Dataset pushed: https://huggingface.co/datasets/{repo_id}")
