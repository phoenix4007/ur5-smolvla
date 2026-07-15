from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from http.client import IncompleteRead
from datetime import datetime, timezone
from pathlib import Path

import requests

from notebook_builder import KernelMode, render_notebook


PIPELINE_ROOT = Path(__file__).resolve().parent.parent
POLL_SEC = 30
TRAIN_TIMEOUT_SEC = 12 * 3600
INFER_TIMEOUT_SEC = 15 * 60
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024
DOWNLOAD_CONNECT_TIMEOUT_SEC = 30
DOWNLOAD_READ_TIMEOUT_SEC = 300
DOWNLOAD_RETRY_ATTEMPTS = 8
DOWNLOAD_RETRY_SLEEP_SEC = 5
CLI_OUTPUT_RETRY_ATTEMPTS = 4
TRAIN_CHECKPOINT_REQUIRED_FILES = (
    "pretrained_model/config.json",
    "pretrained_model/model.safetensors",
    "pretrained_model/policy_postprocessor.json",
    "pretrained_model/policy_postprocessor_step_1_unnormalizer_processor.safetensors",
    "pretrained_model/policy_preprocessor.json",
    "pretrained_model/policy_preprocessor_step_5_normalizer_processor.safetensors",
    "pretrained_model/train_config.json",
    "training_state/optimizer_param_groups.json",
    "training_state/optimizer_state.safetensors",
    "training_state/rng_state.safetensors",
    "training_state/scheduler_state.json",
    "training_state/training_step.json",
)


def _kaggle_json_path() -> Path:
    return Path.home() / ".config" / "kaggle" / "kaggle.json"


def _kaggle_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    if _kaggle_json_path().exists():
        env.pop("KAGGLE_USERNAME", None)
        env.pop("KAGGLE_KEY", None)
    return env


@contextmanager
def _prefer_kaggle_json_auth():
    if not _kaggle_json_path().exists():
        yield
        return

    old_username = os.environ.pop("KAGGLE_USERNAME", None)
    old_key = os.environ.pop("KAGGLE_KEY", None)
    try:
        yield
    finally:
        if old_username is not None:
            os.environ["KAGGLE_USERNAME"] = old_username
        if old_key is not None:
            os.environ["KAGGLE_KEY"] = old_key


def _slug(cfg: dict, mode: KernelMode) -> str:
    return cfg["kaggle"]["kernels"][mode.value]


def _kernel_title(cfg: dict, mode: KernelMode) -> str:
    return _slug(cfg, mode).split("/", 1)[1]


def _notebook_name(cfg: dict, mode: KernelMode) -> str:
    return f"{_kernel_title(cfg, mode)}.ipynb"


def _kernel_metadata(cfg: dict, mode: KernelMode, notebook_name: str) -> dict:
    kaggle_cfg = cfg["kaggle"]
    return {
        "id": _slug(cfg, mode),
        "title": _kernel_title(cfg, mode),
        "code_file": notebook_name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": [],
        "dataset_sources": list(kaggle_cfg.get("dataset_sources", [])),
        "competition_sources": list(kaggle_cfg.get("competition_sources", [])),
        "kernel_sources": list(kaggle_cfg.get("kernel_sources", [])),
        "model_sources": list(kaggle_cfg.get("model_sources", [])),
    }


def _run_kaggle_cmd(args: list[str], cwd: Path | None = None) -> str:
    kaggle_bin = shutil.which("kaggle")
    cmd = [kaggle_bin, *args] if kaggle_bin else [sys.executable, "-m", "kaggle", *args]
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        text=True,
        capture_output=True,
        check=False,
        env=_kaggle_subprocess_env(),
    )
    stderr = (proc.stderr or "").strip()
    stdout = (proc.stdout or "").strip()
    combined = "\n".join(part for part in (stdout, stderr) if part)
    semantic_error_markers = (
        "kernel push error:",
        "maximum batch gpu session count",
    )
    semantic_error = any(marker in combined.lower() for marker in semantic_error_markers)
    if proc.returncode != 0 or semantic_error:
        if "No module named kaggle" in stderr:
            raise RuntimeError(
                "The local Python environment does not have the `kaggle` package installed. "
                "Install `lerobot-remote/requirements.txt` first."
            )
        detail = combined or "unknown kaggle CLI error"
        raise RuntimeError(detail)
    return stdout


def _load_json_if_exists(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _get_kaggle_api():
    try:
        from kaggle.api.kaggle_api_extended import ApiListKernelSessionOutputRequest, KaggleApi
    except ImportError as exc:
        raise RuntimeError(
            "The local Python environment does not have the `kaggle` package installed. "
            "Install `lerobot-remote/requirements.txt` first."
        ) from exc

    api = KaggleApi()
    api.authenticate()
    return api, ApiListKernelSessionOutputRequest


def _parse_total_size(resp: requests.Response, range_start: int) -> int | None:
    content_range = resp.headers.get("Content-Range")
    if content_range and "/" in content_range:
        total = content_range.rsplit("/", 1)[1].strip()
        if total.isdigit():
            return int(total)

    content_length = resp.headers.get("Content-Length")
    if content_length and content_length.isdigit():
        length = int(content_length)
        return range_start + length if resp.status_code == 206 else length

    return None


def _set_last_modified(outfile: Path, resp: requests.Response) -> None:
    last_modified = resp.headers.get("Last-Modified")
    if not last_modified:
        return
    try:
        remote_date = datetime.strptime(last_modified, "%a, %d %b %Y %H:%M:%S %Z")
    except ValueError:
        return
    remote_ts = remote_date.timestamp()
    os.utime(outfile, times=(remote_ts, remote_ts))


def _download_file_with_retries(url: str, outfile: Path, quiet: bool = False) -> None:
    outfile.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for attempt in range(1, DOWNLOAD_RETRY_ATTEMPTS + 1):
        range_start = outfile.stat().st_size if outfile.exists() else 0
        headers = {"Range": f"bytes={range_start}-"} if range_start else {}
        mode = "ab" if range_start else "wb"

        try:
            with requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=(DOWNLOAD_CONNECT_TIMEOUT_SEC, DOWNLOAD_READ_TIMEOUT_SEC),
            ) as resp:
                if resp.status_code == 416:
                    total_size = _parse_total_size(resp, range_start)
                    if total_size is None or range_start >= total_size:
                        if not quiet:
                            print(f"Output file already complete: {outfile}")
                        return
                    outfile.unlink(missing_ok=True)
                    continue

                resp.raise_for_status()

                if range_start and resp.status_code != 206:
                    if not quiet:
                        print(f"Range resume was ignored for {outfile.name}; restarting from zero.")
                    range_start = 0
                    mode = "wb"

                total_size = _parse_total_size(resp, range_start)
                if total_size is not None and outfile.exists() and outfile.stat().st_size >= total_size:
                    if not quiet:
                        print(f"Output file already complete: {outfile}")
                    return

                if not quiet:
                    action = "Resuming" if mode == "ab" else "Downloading"
                    print(f"{action} {outfile.name} -> {outfile.parent}")

                bytes_written = range_start
                with open(outfile, mode) as out:
                    for chunk in resp.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES):
                        if not chunk:
                            continue
                        out.write(chunk)
                        bytes_written += len(chunk)

                if total_size is not None and bytes_written < total_size:
                    raise IOError(
                        f"short download for {outfile.name}: got {bytes_written} / {total_size} bytes"
                    )

                _set_last_modified(outfile, resp)
                if not quiet:
                    print(f"Output file downloaded to {outfile}")
                return
        except (
            IncompleteRead,
            IOError,
            OSError,
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ConnectionError,
            requests.exceptions.ReadTimeout,
        ) as exc:
            last_error = exc
            if attempt == DOWNLOAD_RETRY_ATTEMPTS:
                break
            if not quiet:
                print(
                    f"Download attempt {attempt}/{DOWNLOAD_RETRY_ATTEMPTS} failed for {outfile.name}: {exc}"
                )
                print(f"Retrying in {DOWNLOAD_RETRY_SLEEP_SEC}s...")
            time.sleep(DOWNLOAD_RETRY_SLEEP_SEC)

    raise RuntimeError(f"Failed to download {outfile.name}: {last_error}")


def _download_kernel_output_via_api(cfg: dict, mode: KernelMode, destination: Path) -> Path:
    api, request_cls = _get_kaggle_api()
    owner_slug, kernel_slug = _slug(cfg, mode).split("/", 1)

    with api.build_kaggle_client() as kaggle:
        request = request_cls()
        request.user_name = owner_slug
        request.kernel_slug = kernel_slug
        response = kaggle.kernels.kernels_api_client.list_kernel_session_output(request)

    for item in response.files:
        outfile = destination / item.file_name
        _download_file_with_retries(item.url, outfile, quiet=False)

    if response.log:
        log_path = destination / f"{kernel_slug}.log"
        log_path.write_text(response.log, encoding="utf-8")
        print(f"Kernel log downloaded to {log_path}")

    return destination


def _is_complete_expected_output_file(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _missing_expected_train_output_files(destination: Path) -> list[Path] | None:
    summary = _load_json_if_exists(destination / "bridge_train_summary.json")
    if not summary:
        return None

    output_dir = summary.get("output_dir")
    uploaded_steps = summary.get("uploaded_steps")
    if not isinstance(output_dir, str) or not isinstance(uploaded_steps, list):
        return None

    run_id = Path(output_dir).name
    missing: list[Path] = []
    for step in uploaded_steps:
        if not isinstance(step, str):
            continue
        checkpoint_root = destination / "outputs" / "train" / run_id / "checkpoints" / step
        for rel_path in TRAIN_CHECKPOINT_REQUIRED_FILES:
            candidate = checkpoint_root / rel_path
            if not _is_complete_expected_output_file(candidate):
                missing.append(candidate)
    return missing


def _missing_expected_output_files(mode: KernelMode, destination: Path) -> list[Path] | None:
    if mode is KernelMode.TRAIN:
        return _missing_expected_train_output_files(destination)
    return None


def _repair_train_outputs_from_checkpoint_repo(destination: Path) -> bool:
    summary = _load_json_if_exists(destination / "bridge_train_summary.json")
    if not summary:
        return False

    output_dir = summary.get("output_dir")
    uploaded_steps = summary.get("uploaded_steps")
    checkpoint_repo = summary.get("checkpoint_repo")
    if (
        not isinstance(output_dir, str)
        or not isinstance(uploaded_steps, list)
        or not isinstance(checkpoint_repo, str)
        or not checkpoint_repo
    ):
        return False

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False

    run_id = Path(output_dir).name
    local_checkpoint_root = PIPELINE_ROOT / "checkpoints_hf" / "runs" / run_id / "checkpoints"
    repaired_any = False

    for step in uploaded_steps:
        if not isinstance(step, str):
            continue
        checkpoint_root = destination / "outputs" / "train" / run_id / "checkpoints" / step
        for rel_path in TRAIN_CHECKPOINT_REQUIRED_FILES:
            target = checkpoint_root / rel_path
            if _is_complete_expected_output_file(target):
                continue

            source = local_checkpoint_root / step / rel_path
            if source.exists() and source.stat().st_size > 0:
                print(
                    f"Recovering {target.relative_to(destination)} from local checkpoint mirror",
                    flush=True,
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                repaired_any = True
                continue

            repo_path = f"runs/{run_id}/checkpoints/{step}/{rel_path}"
            print(
                f"Recovering {target.relative_to(destination)} from Hugging Face dataset {checkpoint_repo}",
                flush=True,
            )
            downloaded = hf_hub_download(
                repo_id=checkpoint_repo,
                repo_type="dataset",
                filename=repo_path,
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded, target)
            repaired_any = True

    return repaired_any


def _repair_expected_output_files(mode: KernelMode, destination: Path) -> bool:
    if mode is KernelMode.TRAIN:
        return _repair_train_outputs_from_checkpoint_repo(destination)
    return False


def _download_kernel_output_via_cli(cfg: dict, mode: KernelMode, destination: Path) -> Path:
    last_error: Exception | None = None
    missing = _missing_expected_output_files(mode, destination)
    if missing is not None:
        if not missing:
            return destination
        repaired = _repair_expected_output_files(mode, destination)
        missing = _missing_expected_output_files(mode, destination)
        if repaired and missing is not None and not missing:
            print("Recovered missing Kaggle train output files from the checkpoint repo.")
            return destination

    for attempt in range(1, CLI_OUTPUT_RETRY_ATTEMPTS + 1):
        try:
            _run_kaggle_cmd(["kernels", "output", _slug(cfg, mode), "-p", str(destination), "-o"])
            missing = _missing_expected_output_files(mode, destination)
            if missing is None or not missing:
                return destination
            last_error = RuntimeError(
                "CLI download completed but expected files are still missing: "
                + ", ".join(str(path.relative_to(destination)) for path in missing[:8])
                + (" ..." if len(missing) > 8 else "")
            )
        except Exception as exc:
            last_error = exc
            missing = _missing_expected_output_files(mode, destination)
            if missing is not None and not missing:
                print("Kaggle CLI exited with an error after files were fully downloaded; using completed output.")
                return destination

        repaired = _repair_expected_output_files(mode, destination)
        missing = _missing_expected_output_files(mode, destination)
        if repaired and missing is not None and not missing:
            print("Recovered missing Kaggle train output files from the checkpoint repo.")
            return destination

        if attempt == CLI_OUTPUT_RETRY_ATTEMPTS:
            break

        print(
            f"Kaggle CLI output download attempt {attempt}/{CLI_OUTPUT_RETRY_ATTEMPTS} was incomplete; "
            f"retrying in {DOWNLOAD_RETRY_SLEEP_SEC}s..."
        )
        time.sleep(DOWNLOAD_RETRY_SLEEP_SEC)

    missing = _missing_expected_output_files(mode, destination)
    if missing:
        missing_preview = ", ".join(str(path.relative_to(destination)) for path in missing[:12])
        if len(missing) > 12:
            missing_preview += ", ..."
        raise RuntimeError(
            f"Kaggle output download is incomplete; missing {len(missing)} expected files: {missing_preview}"
        ) from last_error

    if last_error:
        raise RuntimeError(f"Kaggle output download failed: {last_error}") from last_error
    return destination


def render_kernel_bundle(cfg: dict, mode: KernelMode, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    notebook_name = _notebook_name(cfg, mode)
    render_notebook(cfg, mode, output_dir / notebook_name)
    metadata = _kernel_metadata(cfg, mode, notebook_name)
    (output_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output_dir


def trigger_kernel(cfg: dict, mode: KernelMode) -> str:
    with tempfile.TemporaryDirectory(prefix=f"kaggle_{mode.value}_") as tmp:
        bundle_dir = render_kernel_bundle(cfg, mode, Path(tmp))
        output = _run_kaggle_cmd(["kernels", "push", "-p", str(bundle_dir)])
    url = f"https://www.kaggle.com/code/{_slug(cfg, mode)}"
    print(output or f"Kernel pushed: {url}")
    return url


def get_kernel_status(cfg: dict, mode: KernelMode) -> str:
    try:
        raw = _run_kaggle_cmd(["kernels", "status", _slug(cfg, mode)])
    except Exception as exc:
        return f"error: {exc}"
    return raw or "unknown"


def _normalize_status(raw: str) -> str:
    text = raw.strip().lower()
    for status in ("complete", "running", "error", "failed", "cancelled", "queued"):
        if status in text:
            return status
    return text or "unknown"


def wait_for_kernel(cfg: dict, mode: KernelMode) -> str:
    timeout = TRAIN_TIMEOUT_SEC if mode is KernelMode.TRAIN else INFER_TIMEOUT_SEC
    start = time.time()

    while True:
        elapsed = time.time() - start
        if elapsed > timeout:
            raise TimeoutError(f"{mode.value} kernel timed out after {timeout // 60} minutes.")

        raw_status = get_kernel_status(cfg, mode)
        if raw_status.lower().startswith("error:"):
            raise RuntimeError(
                f"Unable to query Kaggle kernel {_slug(cfg, mode)!r}: {raw_status[6:].strip()}"
            )
        status = _normalize_status(raw_status)
        print(f"  [{int(elapsed // 60):3d}m] {status}: {raw_status}")

        if status == "complete":
            return raw_status

        if mode is KernelMode.INFERENCE and status == "running":
            return raw_status

        if status in {"error", "failed", "cancelled"}:
            raise RuntimeError(
                f"Kaggle kernel entered terminal state '{status}'. "
                f"Inspect the run in the Kaggle UI: https://www.kaggle.com/code/{_slug(cfg, mode)}"
            )

        time.sleep(POLL_SEC)


def download_kernel_output(cfg: dict, mode: KernelMode, destination_root: Path) -> Path:
    destination = destination_root / mode.value / _kernel_title(cfg, mode)
    destination.mkdir(parents=True, exist_ok=True)
    try:
        return _download_kernel_output_via_api(cfg, mode, destination)
    except Exception as exc:
        print(f"API output download failed, falling back to Kaggle CLI: {exc}")
        return _download_kernel_output_via_cli(cfg, mode, destination)
