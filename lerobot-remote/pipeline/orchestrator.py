"""
Main local entry point for the Kaggle bridge.

Examples:
  python pipeline/orchestrator.py --mode train
  python pipeline/orchestrator.py --mode serve
  python pipeline/orchestrator.py --mode evaluate
  python pipeline/orchestrator.py --mode status
  python pipeline/orchestrator.py --mode render-train
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    artifacts_root,
    configure_hf_download_env,
    ensure_local_auth,
    load_config,
    load_dotenv_if_available,
    validate_config,
)
from kaggle_runner import (
    download_kernel_output,
    get_kernel_status,
    render_kernel_bundle,
    trigger_kernel,
    wait_for_kernel,
)
from notebook_builder import KernelMode


def download_model_repo(cfg: dict) -> Path:
    from huggingface_hub import snapshot_download

    model_repo = cfg["huggingface"]["model_repo"]
    destination = artifacts_root() / "models" / model_repo.replace("/", "__")
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Downloading model repo only: https://huggingface.co/{model_repo}")
    print(f"Destination: {destination}")
    snapshot_download(
        repo_id=model_repo,
        repo_type="model",
        local_dir=destination,
        token=True,
    )
    return destination


def run_training(cfg: dict, *, model_only: bool = False) -> None:
    from dataset_pusher import push_dataset

    print("\n" + "=" * 60)
    print("STEP 1 — Push local dataset to Hugging Face")
    print("=" * 60)
    push_dataset(
        local_path=Path(cfg["lerobot"]["local_dataset_path"]),
        repo_id=cfg["huggingface"]["dataset_repo"],
        private=bool(cfg["huggingface"].get("dataset_private", True)),
    )

    print("\n" + "=" * 60)
    print("STEP 2 — Push Kaggle training notebook")
    print("=" * 60)
    trigger_kernel(cfg, mode=KernelMode.TRAIN)

    print("\n" + "=" * 60)
    print("STEP 3 — Wait for Kaggle training completion")
    print("=" * 60)
    wait_for_kernel(cfg, mode=KernelMode.TRAIN)

    print("\n" + "=" * 60)
    print("STEP 4 — Download model repo only" if model_only else "STEP 4 — Download Kaggle output files")
    print("=" * 60)
    output_dir = download_model_repo(cfg) if model_only else download_kernel_output(cfg, KernelMode.TRAIN, artifacts_root())

    print("\nTraining finished.")
    print(f"  Model repo: https://huggingface.co/{cfg['huggingface']['model_repo']}")
    print(f"  {'Local model dir' if model_only else 'Kaggle outputs'}: {output_dir}")


def wait_for_existing_training(cfg: dict, *, model_only: bool = False) -> None:
    """Monitor and download an already submitted training kernel."""

    print("\n" + "=" * 60)
    print("STEP 1 — Wait for existing Kaggle training completion")
    print("=" * 60)
    wait_for_kernel(cfg, mode=KernelMode.TRAIN)

    print("\n" + "=" * 60)
    print("STEP 2 — Download model repo only" if model_only else "STEP 2 — Download Kaggle output files")
    print("=" * 60)
    output_dir = download_model_repo(cfg) if model_only else download_kernel_output(cfg, KernelMode.TRAIN, artifacts_root())
    print(f"\nExisting training finished.\n  {'Local model dir' if model_only else 'Kaggle outputs'}: {output_dir}")


def download_outputs(cfg: dict, mode: KernelMode, *, model_only: bool = False) -> None:
    if model_only:
        if mode is not KernelMode.TRAIN:
            raise ValueError("--model-only is only valid with --mode download-train-output.")
        print("\n" + "=" * 60)
        print("STEP 1 — Download model repo only")
        print("=" * 60)
        output_dir = download_model_repo(cfg)
        print(f"\nDownloaded model repo to: {output_dir}")
        return

    print("\n" + "=" * 60)
    print(f"STEP 1 — Download Kaggle {mode.value} output files")
    print("=" * 60)
    output_dir = download_kernel_output(cfg, mode, artifacts_root())
    print(f"\nDownloaded outputs to: {output_dir}")


def start_inference_server(cfg: dict) -> str:
    from tunnel_client import clear_tunnel_url, wait_for_tunnel_url

    clear_tunnel_url(cfg)

    print("\n" + "=" * 60)
    print("STEP 1 — Push Kaggle inference notebook")
    print("=" * 60)
    trigger_kernel(cfg, mode=KernelMode.INFERENCE)

    print("\n" + "=" * 60)
    print("STEP 2 — Wait for Kaggle server to start")
    print("=" * 60)
    wait_for_kernel(cfg, mode=KernelMode.INFERENCE)

    print("\n" + "=" * 60)
    print("STEP 3 — Wait for the published tunnel URL")
    print("=" * 60)
    tunnel_url = wait_for_tunnel_url(cfg, mode=KernelMode.INFERENCE)
    print(f"  Server URL: {tunnel_url}")
    return tunnel_url


def run_evaluation(cfg: dict) -> None:
    from libero_remote_env import run_eval

    tunnel_url = start_inference_server(cfg)

    print("\n" + "=" * 60)
    print("STEP 4 — Run local Libero evaluation against Kaggle server")
    print("=" * 60)
    run_eval(server_url=tunnel_url, cfg=cfg)


def render_mode(cfg: dict, mode: KernelMode, render_dir: Path | None) -> None:
    output_dir = render_dir or (ROOT / "rendered" / mode.value)
    bundle_dir = render_kernel_bundle(cfg, mode, output_dir)
    print(f"Rendered {mode.value} bundle to: {bundle_dir}")


def print_status(cfg: dict) -> None:
    for mode in (KernelMode.TRAIN, KernelMode.INFERENCE):
        label = "Train     " if mode is KernelMode.TRAIN else "Inference "
        print(f"{label}: {get_kernel_status(cfg, mode)}")


def main() -> None:
    load_dotenv_if_available()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "train",
            "wait-train",
            "serve",
            "evaluate",
            "full",
            "status",
            "render-train",
            "render-inference",
            "download-train-output",
            "download-inference-output",
        ],
        required=True,
    )
    parser.add_argument(
        "--render-dir",
        type=Path,
        default=None,
        help="Optional output directory for render-* modes.",
    )
    parser.add_argument(
        "--model-only",
        action="store_true",
        help=(
            "For train, wait-train, or download-train-output, download only "
            "huggingface.model_repo instead of full Kaggle outputs/checkpoints."
        ),
    )
    args = parser.parse_args()
    model_only_modes = {"train", "wait-train", "download-train-output"}
    if args.model_only and args.mode not in model_only_modes:
        parser.error("--model-only is only valid with train, wait-train, or download-train-output.")

    cfg = load_config()
    validate_config(cfg)
    configure_hf_download_env(cfg, verbose=True)
    ensure_local_auth(args.mode, model_only=args.model_only)

    if args.mode == "train":
        run_training(cfg, model_only=args.model_only)
    elif args.mode == "wait-train":
        wait_for_existing_training(cfg, model_only=args.model_only)
    elif args.mode == "serve":
        start_inference_server(cfg)
    elif args.mode == "evaluate":
        run_evaluation(cfg)
    elif args.mode == "full":
        run_training(cfg)
        run_evaluation(cfg)
    elif args.mode == "status":
        print_status(cfg)
    elif args.mode == "render-train":
        render_mode(cfg, KernelMode.TRAIN, args.render_dir)
    elif args.mode == "render-inference":
        render_mode(cfg, KernelMode.INFERENCE, args.render_dir)
    elif args.mode == "download-train-output":
        download_outputs(cfg, KernelMode.TRAIN, model_only=args.model_only)
    elif args.mode == "download-inference-output":
        download_outputs(cfg, KernelMode.INFERENCE)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as exc:
        print(f"\nPipeline error: {exc}")
        raise
