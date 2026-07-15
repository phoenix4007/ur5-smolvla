"""
tunnel_client.py

Polls a private HF Hub repo for the ngrok URL published
by the Kaggle inference server notebook.

The Kaggle notebook writes tunnel_url.txt to HF Hub as soon as
FastAPI + ngrok are live. This file polls until it appears and
the /health endpoint responds.
"""

import os
import time
import requests
from huggingface_hub import HfApi, get_token

TUNNEL_FILE = "tunnel_url.txt"
POLL_SEC = 10
TIMEOUT_SEC = 15 * 60  # 15 minutes


def _require_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise EnvironmentError(
            "Hugging Face auth is missing locally. Set HF_TOKEN in the shell or "
            "lerobot-remote/.env, or run 'hf auth login' in this container."
        )
    return token


def wait_for_tunnel_url(cfg: dict, mode=None) -> str:
    """
    Polls HF Hub tunnel repo until the inference server publishes its URL.
    Returns the full ngrok URL e.g. https://abc123.ngrok.io
    """
    token = _require_hf_token()
    tunnel_repo = cfg["huggingface"]["tunnel_repo"]
    api = HfApi(token=token)

    api.create_repo(
        repo_id=tunnel_repo,
        repo_type="dataset",
        exist_ok=True,
        private=True,
    )

    print(f"  Polling {tunnel_repo} for server URL...")
    start = time.time()

    while True:
        elapsed = time.time() - start
        if elapsed > TIMEOUT_SEC:
            raise TimeoutError(
                f"Inference server did not come online within {TIMEOUT_SEC // 60} minutes."
            )

        if mode is not None:
            from kaggle_runner import _normalize_status, get_kernel_status

            raw_status = get_kernel_status(cfg, mode)
            status = _normalize_status(raw_status)
            if status in {"error", "failed", "cancelled", "complete"}:
                raise RuntimeError(
                    f"Kaggle inference kernel entered terminal state '{status}' while waiting for tunnel URL. "
                    f"Latest status: {raw_status}"
                )

        try:
            local_path = api.hf_hub_download(
                repo_id=tunnel_repo,
                filename=TUNNEL_FILE,
                repo_type="dataset",
                token=token,
                force_download=True,
            )
            with open(local_path) as f:
                url = f.read().strip()

            if url:
                resp = requests.get(f"{url}/health", timeout=5)
                if resp.status_code == 200:
                    print(f"  ✅ Server online: {url}")
                    return url
        except Exception:
            pass

        print(f"  [{int(elapsed):3d}s] waiting for server...")
        time.sleep(POLL_SEC)


def clear_tunnel_url(cfg: dict):
    """Optionally clear the stored URL after a session ends."""
    token = _require_hf_token()
    tunnel_repo = cfg["huggingface"]["tunnel_repo"]
    api = HfApi(token=token)
    try:
        api.delete_file(
            path_in_repo=TUNNEL_FILE,
            repo_id=tunnel_repo,
            repo_type="dataset",
            token=token,
        )
    except Exception:
        pass
