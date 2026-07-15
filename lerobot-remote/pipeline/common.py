from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_HF_DOWNLOAD_ENV = {
    "HF_XET_HIGH_PERFORMANCE": "1",
    "HF_XET_NUM_CONCURRENT_RANGE_GETS": "32",
    "HF_HUB_DOWNLOAD_TIMEOUT": "60",
    "HF_HUB_ETAG_TIMEOUT": "30",
}


def load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def load_config() -> dict:
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must decode to a dictionary.")
    return cfg


def validate_config(cfg: dict) -> None:
    kaggle_secrets = cfg.get("kaggle", {}).get("secrets", {})

    hf_secret_name = kaggle_secrets.get("hf_token")
    if isinstance(hf_secret_name, str) and hf_secret_name.startswith("hf_"):
        raise ValueError(
            "config.yaml -> kaggle.secrets.hf_token must be the Kaggle notebook secret name "
            "(usually 'HF_TOKEN'), not the Hugging Face token value itself."
        )

    ngrok_secret_name = kaggle_secrets.get("ngrok_auth_token")
    if isinstance(ngrok_secret_name, str) and ngrok_secret_name.startswith("cr_"):
        raise ValueError(
            "config.yaml -> kaggle.secrets.ngrok_auth_token must be the Kaggle notebook "
            "secret name (usually 'NGROK_AUTH_TOKEN'), not the ngrok credential value itself."
        )

    kernels = cfg.get("kaggle", {}).get("kernels", {})
    for mode in ("train", "inference"):
        kernel_ref = kernels.get(mode)
        if not isinstance(kernel_ref, str) or kernel_ref.count("/") != 1:
            raise ValueError(f"config.yaml -> kaggle.kernels.{mode} must be 'owner/kernel-slug'.")
        _, kernel_slug = kernel_ref.split("/", 1)
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", kernel_slug):
            raise ValueError(
                f"config.yaml -> kaggle.kernels.{mode} has a non-canonical slug: {kernel_ref!r}. "
                "Use lowercase letters, digits, and hyphens only; Kaggle rewrites underscores and then "
                "status polling targets the wrong kernel."
            )


def hf_download_env_from_config(cfg: dict) -> dict[str, str]:
    download_cfg = cfg.get("runtime", {}).get("hf_download", {})
    if download_cfg is None:
        download_cfg = {}
    if not isinstance(download_cfg, dict):
        raise ValueError("config.yaml -> runtime.hf_download must be a dictionary when provided.")
    if download_cfg.get("enabled", True) is False:
        return {}

    env = dict(DEFAULT_HF_DOWNLOAD_ENV)
    if "xet_high_performance" in download_cfg:
        env["HF_XET_HIGH_PERFORMANCE"] = "1" if download_cfg["xet_high_performance"] else "0"
    if "num_concurrent_range_gets" in download_cfg:
        env["HF_XET_NUM_CONCURRENT_RANGE_GETS"] = str(int(download_cfg["num_concurrent_range_gets"]))
    if "hub_download_timeout" in download_cfg:
        env["HF_HUB_DOWNLOAD_TIMEOUT"] = str(int(download_cfg["hub_download_timeout"]))
    if "hub_etag_timeout" in download_cfg:
        env["HF_HUB_ETAG_TIMEOUT"] = str(int(download_cfg["hub_etag_timeout"]))
    return env


def configure_hf_download_env(cfg: dict, *, verbose: bool = False) -> dict[str, str]:
    env = hf_download_env_from_config(cfg)
    for key, value in env.items():
        os.environ.setdefault(key, value)
    if verbose and env:
        active = {key: os.environ.get(key, value) for key, value in env.items()}
        print(f"Hugging Face download env: {active}")
    return env


def has_local_kaggle_auth() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return (Path.home() / ".config" / "kaggle" / "kaggle.json").exists()


def has_local_hf_auth() -> bool:
    token = os.environ.get("HF_TOKEN")
    if token:
        return True

    try:
        from huggingface_hub import get_token

        return bool(get_token())
    except ImportError:
        return False


def ensure_local_auth(mode: str, *, model_only: bool = False) -> None:
    needs_hf = mode in {"train", "full", "serve", "evaluate"}
    if model_only and mode in {"train", "wait-train", "download-train-output"}:
        needs_hf = True

    if needs_hf and not has_local_hf_auth():
        raise EnvironmentError(
            "Hugging Face auth is missing locally. Set HF_TOKEN in the shell or "
            "lerobot-remote/.env, or run 'hf auth login' in this container."
        )

    needs_kaggle = mode in {
        "train",
        "wait-train",
        "serve",
        "evaluate",
        "full",
        "status",
        "download-train-output",
        "download-inference-output",
    }
    if model_only and mode == "download-train-output":
        needs_kaggle = False

    if needs_kaggle and not has_local_kaggle_auth():
        raise EnvironmentError(
            "Kaggle auth is missing locally. Set KAGGLE_USERNAME and KAGGLE_KEY in the shell "
            "or lerobot-remote/.env, or create ~/.config/kaggle/kaggle.json in this container."
        )


def artifacts_root() -> Path:
    return ROOT / "artifacts"
