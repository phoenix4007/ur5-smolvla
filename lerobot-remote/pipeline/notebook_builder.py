from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from textwrap import dedent

from common import hf_download_env_from_config


class KernelMode(str, Enum):
    TRAIN = "train"
    INFERENCE = "inference"


PI_POLICY_TYPES = {"pi0", "pi05", "pi0_fast"}
LEROBOT_RUNTIME_VERSION = "0.5.1"


def _default_install_spec_for_policy(policy_type: str) -> str:
    extra = "pi" if policy_type in PI_POLICY_TYPES else "smolvla"
    return f"lerobot[{extra}]=={LEROBOT_RUNTIME_VERSION}"


def _resolve_install_spec(cfg: dict) -> str:
    runtime_cfg = cfg["runtime"]
    policy_type = str(cfg["lerobot"]["policy"].get("type", "smolvla")).strip().lower()
    configured = str(runtime_cfg.get("install_spec", "auto") or "auto").strip()
    if not configured or configured.lower() == "auto":
        return _default_install_spec_for_policy(policy_type)
    if configured in {
        "lerobot[smolvla]",
        "lerobot[pi]",
        "lerobot[smolvla,dataset]",
        "lerobot[pi,dataset]",
    }:
        return _default_install_spec_for_policy(policy_type)
    return configured


def _source_lines(source: str) -> list[str]:
    return dedent(source).lstrip("\n").splitlines(keepends=True)


def _markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _source_lines(source),
    }


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _source_lines(source),
    }


def _notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _runtime_payload(cfg: dict, mode: KernelMode) -> dict:
    policy_cfg = cfg["lerobot"]["policy"]
    train_cfg = cfg["lerobot"]["training"]
    infer_cfg = cfg["inference"]
    hf_cfg = cfg["huggingface"]
    kaggle_cfg = cfg["kaggle"]
    runtime_cfg = cfg["runtime"]
    libero_cfg = cfg["libero"]

    payload = {
        "hf_token_secret": kaggle_cfg["secrets"]["hf_token"],
        "install_spec": _resolve_install_spec(cfg),
        "lerobot_version": LEROBOT_RUNTIME_VERSION,
        "extra_pip_packages": list(runtime_cfg.get("extra_pip_packages", [])),
        "torch_packages": list(runtime_cfg.get("torch_packages", [])),
        "torch_index_url": runtime_cfg.get("torch_index_url"),
        "uninstall_packages": list(runtime_cfg.get("uninstall_packages", [])),
        "hf_download_env": hf_download_env_from_config(cfg),
        "model_repo": hf_cfg["model_repo"],
        "policy_type": policy_cfg.get("type", "smolvla"),
        "base_policy_path": policy_cfg["path"],
        "policy_n_action_steps": policy_cfg.get("n_action_steps"),
        "model_private": bool(hf_cfg.get("model_private", True)),
        "policy_device": policy_cfg["device"],
        "policy_use_amp": bool(policy_cfg.get("use_amp", True)),
    }

    if mode is KernelMode.TRAIN:
        payload.update(
            {
                "dataset_repo": hf_cfg["dataset_repo"],
                "policy_path": policy_cfg["path"],
                "batch_size": int(train_cfg["batch_size"]),
                "steps": int(train_cfg["steps"]),
                "job_name": train_cfg["job_name"],
                "num_workers": int(train_cfg.get("num_workers", 4)),
                "save_freq": int(train_cfg.get("save_freq", train_cfg["steps"])),
                "seed": train_cfg.get("seed"),
                "image_transforms": bool(train_cfg.get("image_transforms", True)),
                "extra_cli_args": list(train_cfg.get("extra_cli_args", [])),
                "upload_checkpoints": bool(train_cfg.get("upload_checkpoints", True)),
                "resume_from_latest_checkpoint": bool(train_cfg.get("resume_from_latest_checkpoint", True)),
                "checkpoint_upload_interval_sec": int(train_cfg.get("checkpoint_upload_interval_sec", 60)),
                "checkpoint_repo": hf_cfg.get("checkpoint_repo"),
                "checkpoint_private": bool(hf_cfg.get("checkpoint_private", True)),
                "output_dir": "/kaggle/working/outputs/train",
            }
        )
    else:
        payload.update(
            {
                "tunnel_repo": hf_cfg["tunnel_repo"],
                "tunnel_private": bool(hf_cfg.get("tunnel_private", True)),
                "ngrok_auth_token_secret": kaggle_cfg["secrets"]["ngrok_auth_token"],
                "camera_keys": list(libero_cfg["camera_keys"]),
                "robot_state_key": libero_cfg["robot_state_key"],
                "port": int(infer_cfg["server_port"]),
                "use_amp": bool(infer_cfg.get("use_amp", True)),
            }
        )

    return payload


def _config_cell(payload: dict) -> dict:
    payload_json = json.dumps(payload, indent=2, sort_keys=True)
    return _code_cell(
        f"""import json\n\nREMOTE_BRIDGE_CONFIG = json.loads(r'''{payload_json}''')\nprint(json.dumps(REMOTE_BRIDGE_CONFIG, indent=2))\n"""
    )


def _hf_download_env_cell() -> dict:
    return _code_cell(
        '''
        import os

        cfg = REMOTE_BRIDGE_CONFIG
        hf_download_env = dict(cfg.get("hf_download_env", {}))
        for key, value in hf_download_env.items():
            os.environ.setdefault(key, str(value))
        print("Hugging Face download env:", {key: os.environ.get(key) for key in hf_download_env})
        '''
    )



def _training_cells(payload: dict) -> list[dict]:
    return [
        _markdown_cell(
            '''
            # LeRobot Kaggle Training

            This notebook is generated by the local bridge. It fine-tunes a policy on a
            Hugging Face LeRobot dataset and pushes the resulting model back to the Hub.
            '''
        ),
        _config_cell(payload),
        _hf_download_env_cell(),
        _code_cell(
            '''
            import subprocess
            import sys

            cfg = REMOTE_BRIDGE_CONFIG

            uninstall_packages = list(cfg.get("uninstall_packages", []))
            if uninstall_packages:
                subprocess.run(
                    [sys.executable, "-m", "pip", "uninstall", "-y", *uninstall_packages],
                    check=False,
                )
                print("Uninstalled:", uninstall_packages)

            torch_packages = list(cfg.get("torch_packages", []))
            torch_index_url = cfg.get("torch_index_url")
            if torch_packages:
                cmd = [sys.executable, "-m", "pip", "install", "-q", *torch_packages]
                if torch_index_url:
                    cmd.extend(["--index-url", torch_index_url])
                subprocess.run(cmd, check=True)
                print("Installed torch stack:", torch_packages)

            packages = [cfg["install_spec"], *cfg.get("extra_pip_packages", [])]
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
            print("Installed:", packages)

            import importlib.util
            import importlib.metadata
            from pathlib import Path

            installed_lerobot_version = importlib.metadata.version("lerobot")
            if installed_lerobot_version != cfg["lerobot_version"]:
                raise RuntimeError(
                    f"LeRobot version mismatch: installed={installed_lerobot_version}, "
                    f"required={cfg['lerobot_version']}. Resume requires the checkpoint's config schema."
                )
            print("LeRobot version:", installed_lerobot_version)
            if importlib.util.find_spec("av") is None:
                raise RuntimeError(
                    "LeRobot dataset dependency 'av' is missing after installation. "
                    "Install the pinned LeRobot runtime with its policy extra."
                )
            import av
            print("PyAV version:", av.__version__)

            def patch_lerobot_groot_import() -> None:
                spec = importlib.util.find_spec("lerobot")
                if spec is None or not spec.submodule_search_locations:
                    raise RuntimeError("Unable to locate installed lerobot package for compatibility patch.")
                package_root = Path(list(spec.submodule_search_locations)[0])
                replacements = {
                    package_root / "policies" / "__init__.py": [
                        (
                            "from .groot.configuration_groot import GrootConfig as GrootConfig",
                            "try:\\n    from .groot.configuration_groot import GrootConfig as GrootConfig\\nexcept Exception:\\n    class GrootConfig: ...",
                        )
                    ],
                    package_root / "policies" / "factory.py": [
                        (
                            "from lerobot.policies.groot.configuration_groot import GrootConfig",
                            "try:\\n    from lerobot.policies.groot.configuration_groot import GrootConfig\\nexcept Exception:\\n    class GrootConfig: ...",
                        )
                    ],
                }
                for path, pairs in replacements.items():
                    text = path.read_text(encoding="utf-8")
                    patched = False
                    for target, replacement in pairs:
                        if replacement in text:
                            patched = True
                            continue
                        if target in text:
                            text = text.replace(target, replacement)
                            patched = True
                    if patched:
                        path.write_text(text, encoding="utf-8")
                        print(f"Patched optional GROOT import in {path}")

            patch_lerobot_groot_import()
            '''
        ),
        _code_cell(
            '''
            import json
            import importlib.metadata
            import os
            import shutil
            import subprocess
            import time
            from datetime import datetime, timezone
            from pathlib import Path
            from tempfile import NamedTemporaryFile
            from uuid import uuid4

            import torch
            from huggingface_hub import HfApi, hf_hub_download, login, snapshot_download
            from kaggle_secrets import UserSecretsClient

            cfg = REMOTE_BRIDGE_CONFIG
            runtime_manifest = {
                "lerobot": importlib.metadata.version("lerobot"),
                "torch": importlib.metadata.version("torch"),
                "torchvision": importlib.metadata.version("torchvision"),
                "av": importlib.metadata.version("av"),
                "draccus": importlib.metadata.version("draccus"),
                "transformers": importlib.metadata.version("transformers"),
            }
            print("Runtime manifest:", json.dumps(runtime_manifest, indent=2, sort_keys=True))
            secrets = UserSecretsClient()
            hf_token = os.environ.get("HF_TOKEN", "").strip()
            if not hf_token:
                try:
                    hf_token = (secrets.get_secret(cfg["hf_token_secret"]) or "").strip()
                except Exception as exc:
                    print(f"HF secret lookup failed for {cfg['hf_token_secret']}: {exc}")
            if not hf_token:
                raise RuntimeError(
                    "Hugging Face token is missing. Set Kaggle secret "
                    f"{cfg['hf_token_secret']!r} or export HF_TOKEN in the notebook runtime."
                )
            os.environ["HF_TOKEN"] = hf_token
            login(token=hf_token, add_to_git_credential=False)
            hub_api = HfApi(token=hf_token)

            requested_device = cfg.get("policy_device", "cuda")
            print(f"torch={torch.__version__} cuda={torch.version.cuda}")
            print(f"cuda_available={torch.cuda.is_available()} device_count={torch.cuda.device_count()}")
            if requested_device == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "Kaggle did not provide a usable CUDA device for this run. "
                        "Check the notebook accelerator/quota and rerun on a GPU session."
                    )
                capability = torch.cuda.get_device_capability(0)
                device_name = torch.cuda.get_device_name(0)
                arch_tag = f"sm_{capability[0]}{capability[1]}"
                arch_list = list(torch.cuda.get_arch_list())
                print(f"CUDA device: {device_name} ({arch_tag})")
                print(f"compiled_arches={arch_list}")
                if arch_tag not in arch_list:
                    raise RuntimeError(
                        f"PyTorch {torch.__version__} was not built with support for {arch_tag}. "
                        f"Compiled arch list: {arch_list}. Retry on a newer Kaggle GPU or change the pinned torch stack."
                    )
                _ = torch.zeros(1, device="cuda") + 1

            checkpoint_repo = cfg.get("checkpoint_repo")
            checkpoint_private = bool(cfg.get("checkpoint_private", True))
            upload_checkpoints = bool(cfg.get("upload_checkpoints", True)) and bool(checkpoint_repo)
            resume_from_latest_checkpoint = bool(cfg.get("resume_from_latest_checkpoint", True))
            checkpoint_upload_interval_sec = int(cfg.get("checkpoint_upload_interval_sec", 60))

            output_root = Path(cfg["output_dir"])
            output_root.mkdir(parents=True, exist_ok=True)

            if upload_checkpoints:
                hub_api.create_repo(
                    repo_id=checkpoint_repo,
                    repo_type="dataset",
                    exist_ok=True,
                    private=checkpoint_private,
                )

            def upload_json(payload, path_in_repo, commit_message):
                if not upload_checkpoints:
                    return
                with NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    json.dump(payload, f, indent=2)
                    tmp_path = Path(f.name)
                try:
                    hub_api.upload_file(
                        path_or_fileobj=str(tmp_path),
                        path_in_repo=path_in_repo,
                        repo_id=checkpoint_repo,
                        repo_type="dataset",
                        commit_message=commit_message,
                    )
                finally:
                    tmp_path.unlink(missing_ok=True)

            def load_latest_manifest():
                if not upload_checkpoints or not resume_from_latest_checkpoint:
                    return None
                try:
                    manifest_path = hf_hub_download(
                        repo_id=checkpoint_repo,
                        repo_type="dataset",
                        filename="latest_checkpoint.json",
                        token=hf_token,
                        force_download=True,
                    )
                except Exception:
                    return None
                return json.loads(Path(manifest_path).read_text(encoding="utf-8"))

            def restore_checkpoint(manifest):
                run_id = manifest["run_id"]
                step_identifier = manifest["step_identifier"]
                repo_path = manifest["repo_path"]
                restored_output_dir = output_root / run_id
                restored_checkpoint_dir = restored_output_dir / "checkpoints" / step_identifier
                if restored_checkpoint_dir.exists():
                    return restored_output_dir, restored_checkpoint_dir

                restore_root = Path("/kaggle/working/resume_cache") / run_id
                if restore_root.exists():
                    shutil.rmtree(restore_root)
                snapshot_download(
                    repo_id=checkpoint_repo,
                    repo_type="dataset",
                    local_dir=restore_root,
                    allow_patterns=[f"{repo_path}/*", f"{repo_path}/**"],
                    token=hf_token,
                )
                source_dir = restore_root / repo_path
                if not source_dir.exists():
                    raise FileNotFoundError(
                        f"Downloaded checkpoint path not found in checkpoint repo: {repo_path}"
                    )
                restored_checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source_dir, restored_checkpoint_dir, dirs_exist_ok=True)
                return restored_output_dir, restored_checkpoint_dir

            def download_resume_train_config(manifest):
                repo_path = manifest["repo_path"]
                filename = f"{repo_path}/pretrained_model/train_config.json"
                return Path(
                    hf_hub_download(
                        repo_id=checkpoint_repo,
                        repo_type="dataset",
                        filename=filename,
                        token=hf_token,
                        force_download=True,
                    )
                )

            def validate_resume_compatibility(manifest, train_config_path):
                recorded_runtime = manifest.get("runtime")
                if isinstance(recorded_runtime, dict):
                    recorded_lerobot = recorded_runtime.get("lerobot")
                    if recorded_lerobot and recorded_lerobot != runtime_manifest["lerobot"]:
                        raise RuntimeError(
                            "Checkpoint/runtime LeRobot mismatch: "
                            f"checkpoint={recorded_lerobot}, installed={runtime_manifest['lerobot']}."
                        )

                import importlib
                import sys
                from lerobot.configs.policies import PreTrainedConfig
                from lerobot.configs.train import TrainPipelineConfig

                policy_registration_modules = {
                    "smolvla": "lerobot.policies.smolvla.configuration_smolvla",
                    "pi0": "lerobot.policies.pi0.configuration_pi0",
                    "pi05": "lerobot.policies.pi05.configuration_pi05",
                    "pi0_fast": "lerobot.policies.pi0_fast.configuration_pi0_fast",
                }
                policy_type = str(cfg.get("policy_type", "")).strip().lower()
                registration_module = policy_registration_modules.get(policy_type)
                if registration_module is None:
                    raise RuntimeError(
                        f"Resume preflight does not know the registration module for policy {policy_type!r}."
                    )
                importlib.import_module(registration_module)
                if policy_type not in PreTrainedConfig._choice_registry:
                    raise RuntimeError(
                        f"Policy registration failed for {policy_type!r} after importing {registration_module!r}."
                    )

                probe_args = [
                    "--resume=true",
                    f"--steps={cfg['steps']}",
                    f"--save_freq={cfg['save_freq']}",
                ]
                argv_backup = list(sys.argv)
                try:
                    sys.argv = ["lerobot-train", f"--config_path={train_config_path}", *probe_args]
                    TrainPipelineConfig.from_pretrained(train_config_path, cli_args=probe_args)
                except Exception as exc:
                    raise RuntimeError(
                        "Checkpoint configuration is incompatible with the installed training runtime. "
                        f"LeRobot={runtime_manifest['lerobot']} config={train_config_path}: {exc}"
                    ) from exc
                finally:
                    sys.argv = argv_backup
                print(
                    "Resume compatibility check passed: "
                    f"LeRobot={runtime_manifest['lerobot']} config={train_config_path}"
                )

            resume_manifest = load_latest_manifest()
            resume_checkpoint_dir = None
            if resume_manifest is not None:
                latest_step = int(resume_manifest.get("step", 0))
                target_step = int(cfg["steps"])
                if latest_step >= target_step:
                    raise RuntimeError(
                        "Latest checkpoint already satisfies the requested training horizon: "
                        f"checkpoint step={latest_step}, requested steps={target_step}. "
                        "Increase `lerobot.training.steps` above the latest checkpoint step, "
                        "or disable resume / change the checkpoint repo if you intend to start a new run."
                    )
                resume_train_config = download_resume_train_config(resume_manifest)
                validate_resume_compatibility(resume_manifest, resume_train_config)
                output_dir, resume_checkpoint_dir = restore_checkpoint(resume_manifest)
                print(
                    f"Resuming from checkpoint repo {checkpoint_repo}: "
                    f"run={resume_manifest['run_id']} step={resume_manifest['step_identifier']}"
                )
            else:
                run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                output_dir = output_root / run_stamp
                if output_dir.exists():
                    output_dir = output_root / f"{run_stamp}_{uuid4().hex[:6]}"

            uploaded_steps = set()
            observed_signatures = {}
            if resume_manifest is not None:
                uploaded_steps.add(resume_manifest["step_identifier"])

            def checkpoint_ready_signature(step_dir):
                model_file = step_dir / "pretrained_model" / "model.safetensors"
                config_file = step_dir / "pretrained_model" / "train_config.json"
                optimizer_file = step_dir / "training_state" / "optimizer_state.safetensors"
                step_file = step_dir / "training_state" / "training_step.json"
                required = [model_file, config_file, optimizer_file, step_file]
                if any(not path.exists() for path in required):
                    return None
                if model_file.stat().st_size == 0 or optimizer_file.stat().st_size == 0:
                    return None
                return (
                    model_file.stat().st_size,
                    config_file.stat().st_size,
                    optimizer_file.stat().st_size,
                    step_file.stat().st_size,
                )

            def build_manifest(step_dir):
                step_identifier = step_dir.name
                return {
                    "run_id": output_dir.name,
                    "step_identifier": step_identifier,
                    "step": int(step_identifier),
                    "repo_path": f"runs/{output_dir.name}/checkpoints/{step_identifier}",
                    "output_dir": str(output_dir),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "runtime": runtime_manifest,
                }

            def sync_checkpoints(force=False):
                if not upload_checkpoints:
                    return
                checkpoints_root = output_dir / "checkpoints"
                if not checkpoints_root.exists():
                    return
                step_dirs = sorted(
                    p for p in checkpoints_root.iterdir() if p.is_dir() and p.name != "last"
                )
                for step_dir in step_dirs:
                    step_identifier = step_dir.name
                    if step_identifier in uploaded_steps:
                        continue
                    signature = checkpoint_ready_signature(step_dir)
                    if signature is None:
                        continue
                    if not force:
                        previous_signature = observed_signatures.get(step_identifier)
                        observed_signatures[step_identifier] = signature
                        if previous_signature != signature:
                            continue
                    manifest = build_manifest(step_dir)
                    repo_path = manifest["repo_path"]
                    print(f"Uploading checkpoint {step_identifier} to {checkpoint_repo}:{repo_path}")
                    hub_api.upload_folder(
                        folder_path=str(step_dir),
                        path_in_repo=repo_path,
                        repo_id=checkpoint_repo,
                        repo_type="dataset",
                        commit_message=(
                            f"Upload checkpoint {step_identifier} for training run {output_dir.name}"
                        ),
                        ignore_patterns=["*.tmp", "*.lock"],
                    )
                    upload_json(
                        manifest,
                        "latest_checkpoint.json",
                        f"Update latest checkpoint to {step_identifier} for {output_dir.name}",
                    )
                    upload_json(
                        manifest,
                        f"runs/{output_dir.name}/latest_checkpoint.json",
                        f"Update run manifest for {output_dir.name} to {step_identifier}",
                    )
                    uploaded_steps.add(step_identifier)
                    print(f"Checkpoint uploaded: {checkpoint_repo}:{repo_path}")

            if resume_checkpoint_dir is not None:
                cmd = [
                    "lerobot-train",
                    f"--config_path={resume_checkpoint_dir / 'pretrained_model' / 'train_config.json'}",
                    "--resume=true",
                    f"--steps={cfg['steps']}",
                    f"--save_freq={cfg['save_freq']}",
                ]
            else:
                cmd = ["lerobot-train", f"--policy.path={cfg['policy_path']}"]

                cmd.extend(
                    [
                        f"--dataset.repo_id={cfg['dataset_repo']}",
                        f"--policy.device={cfg['policy_device']}",
                        f"--policy.use_amp={str(bool(cfg['policy_use_amp'])).lower()}",
                        "--policy.push_to_hub=true",
                        f"--policy.repo_id={cfg['model_repo']}",
                        f"--policy.private={str(bool(cfg['model_private'])).lower()}",
                        f"--batch_size={cfg['batch_size']}",
                        f"--steps={cfg['steps']}",
                        f"--output_dir={output_dir}",
                        f"--job_name={cfg['job_name']}",
                        f"--num_workers={cfg['num_workers']}",
                        f"--save_freq={cfg['save_freq']}",
                        "--wandb.enable=false",
                    ]
                )

                if cfg.get("policy_n_action_steps") is not None:
                    cmd.append(f"--policy.n_action_steps={int(cfg['policy_n_action_steps'])}")

                if cfg.get("seed") is not None:
                    cmd.append(f"--seed={cfg['seed']}")

                cmd.append(
                    f"--dataset.image_transforms.enable={str(bool(cfg['image_transforms'])).lower()}"
                )
                cmd.extend(cfg.get("extra_cli_args", []))

            print("Running command:")
            print(" ".join(str(part) for part in cmd))
            proc = subprocess.Popen(cmd)
            returncode = None
            try:
                while returncode is None:
                    sync_checkpoints(force=False)
                    time.sleep(checkpoint_upload_interval_sec)
                    returncode = proc.poll()
            finally:
                if returncode is None:
                    returncode = proc.wait()
                sync_checkpoints(force=True)

            if returncode != 0:
                raise subprocess.CalledProcessError(returncode, cmd)

            summary = {
                "model_repo": cfg["model_repo"],
                "dataset_repo": cfg["dataset_repo"],
                "policy_path": cfg["policy_path"],
                "steps": cfg["steps"],
                "batch_size": cfg["batch_size"],
                "output_dir": str(output_dir),
                "checkpoint_repo": checkpoint_repo,
                "uploaded_steps": sorted(uploaded_steps),
            }
            Path("/kaggle/working/bridge_train_summary.json").write_text(
                json.dumps(summary, indent=2),
                encoding="utf-8",
            )
            print(f"Model pushed to: https://huggingface.co/{cfg['model_repo']}")
            if checkpoint_repo:
                print(f"Checkpoint repo: https://huggingface.co/datasets/{checkpoint_repo}")
            '''
        ),
    ]


def _inference_cells(payload: dict) -> list[dict]:
    return [
        _markdown_cell(
            '''
            # LeRobot Kaggle Inference Server

            This notebook is generated by the local bridge. It loads a Hugging Face policy,
            serves `/health`, `/act`, and `/reset`, and publishes a fresh `ngrok` URL back
            to Hugging Face so the local machine can find it.
            '''
        ),
        _config_cell(payload),
        _hf_download_env_cell(),
        _code_cell(
            '''
            import subprocess
            import sys

            cfg = REMOTE_BRIDGE_CONFIG

            uninstall_packages = list(cfg.get("uninstall_packages", []))
            if uninstall_packages:
                subprocess.run(
                    [sys.executable, "-m", "pip", "uninstall", "-y", *uninstall_packages],
                    check=False,
                )
                print("Uninstalled:", uninstall_packages)

            torch_packages = list(cfg.get("torch_packages", []))
            torch_index_url = cfg.get("torch_index_url")
            if torch_packages:
                cmd = [sys.executable, "-m", "pip", "install", "-q", *torch_packages]
                if torch_index_url:
                    cmd.extend(["--index-url", torch_index_url])
                subprocess.run(cmd, check=True)
                print("Installed torch stack:", torch_packages)

            packages = [
                cfg["install_spec"],
                *cfg.get("extra_pip_packages", []),
                "fastapi",
                "uvicorn[standard]",
                "pyngrok",
                "opencv-python-headless",
            ]
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
            print("Installed:", packages)

            import importlib.util
            import importlib.metadata
            from pathlib import Path

            installed_lerobot_version = importlib.metadata.version("lerobot")
            if installed_lerobot_version != cfg["lerobot_version"]:
                raise RuntimeError(
                    f"LeRobot version mismatch: installed={installed_lerobot_version}, "
                    f"required={cfg['lerobot_version']}. Inference must match training."
                )
            print("LeRobot version:", installed_lerobot_version)
            if importlib.util.find_spec("av") is None:
                raise RuntimeError(
                    "LeRobot dataset dependency 'av' is missing after installation. "
                    "Install the pinned LeRobot runtime with its policy extra."
                )
            import av
            print("PyAV version:", av.__version__)

            def patch_lerobot_groot_import() -> None:
                spec = importlib.util.find_spec("lerobot")
                if spec is None or not spec.submodule_search_locations:
                    raise RuntimeError("Unable to locate installed lerobot package for compatibility patch.")
                package_root = Path(list(spec.submodule_search_locations)[0])
                replacements = {
                    package_root / "policies" / "__init__.py": [
                        (
                            "from .groot.configuration_groot import GrootConfig as GrootConfig",
                            "try:\\n    from .groot.configuration_groot import GrootConfig as GrootConfig\\nexcept Exception:\\n    class GrootConfig: ...",
                        )
                    ],
                    package_root / "policies" / "factory.py": [
                        (
                            "from lerobot.policies.groot.configuration_groot import GrootConfig",
                            "try:\\n    from lerobot.policies.groot.configuration_groot import GrootConfig\\nexcept Exception:\\n    class GrootConfig: ...",
                        )
                    ],
                }
                for path, pairs in replacements.items():
                    text = path.read_text(encoding="utf-8")
                    patched = False
                    for target, replacement in pairs:
                        if replacement in text:
                            patched = True
                            continue
                        if target in text:
                            text = text.replace(target, replacement)
                            patched = True
                    if patched:
                        path.write_text(text, encoding="utf-8")
                        print(f"Patched optional GROOT import in {path}")

            patch_lerobot_groot_import()
            '''
        ),
        _code_cell(
            '''
            import base64
            import json
            import os
            import tempfile
            import threading
            import time
            from pathlib import Path
            from typing import Any

            import cv2
            import numpy as np
            import torch
            import uvicorn
            from fastapi import FastAPI, HTTPException
            from huggingface_hub import HfApi, login, snapshot_download
            from kaggle_secrets import UserSecretsClient
            from lerobot.configs.types import FeatureType
            from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
            from pydantic import BaseModel
            from pyngrok import conf, ngrok

            cfg = REMOTE_BRIDGE_CONFIG
            secrets = UserSecretsClient()
            hf_token = os.environ.get("HF_TOKEN", "").strip()
            if not hf_token:
                try:
                    hf_token = (secrets.get_secret(cfg["hf_token_secret"]) or "").strip()
                except Exception as exc:
                    print(f"HF secret lookup failed for {cfg['hf_token_secret']}: {exc}")
            if not hf_token:
                raise RuntimeError(
                    "Hugging Face token is missing. Set Kaggle secret "
                    f"{cfg['hf_token_secret']!r} or export HF_TOKEN in the notebook runtime."
                )
            ngrok_token = os.environ.get("NGROK_AUTH_TOKEN", "").strip()
            if not ngrok_token:
                try:
                    ngrok_token = (secrets.get_secret(cfg["ngrok_auth_token_secret"]) or "").strip()
                except Exception as exc:
                    print(f"ngrok secret lookup failed for {cfg['ngrok_auth_token_secret']}: {exc}")
            if not ngrok_token:
                raise RuntimeError(
                    "ngrok auth token is missing. Set Kaggle secret "
                    f"{cfg['ngrok_auth_token_secret']!r} or export NGROK_AUTH_TOKEN in the notebook runtime."
                )
            os.environ["HF_TOKEN"] = hf_token
            os.environ["NGROK_AUTH_TOKEN"] = ngrok_token
            login(token=hf_token, add_to_git_credential=False)

            requested_device = cfg.get("policy_device", "cuda")
            device = requested_device if torch.cuda.is_available() else "cpu"
            use_amp = bool(cfg.get("use_amp", True)) and str(device).startswith("cuda")
            port = int(cfg["port"])

            def validate_ngrok_token(token: str) -> None:
                token = str(token or "").strip()
                if not token:
                    raise RuntimeError("ngrok auth token is empty.")
                if token.startswith(("cr_", "api_", "sk_")):
                    raise RuntimeError(
                        "The configured NGROK_AUTH_TOKEN does not look like an ngrok authtoken. "
                        "Use the token from https://dashboard.ngrok.com/get-started/your-authtoken, "
                        "not an API key, client secret, or other ngrok credential."
                    )

            validate_ngrok_token(ngrok_token)

            def resolve_model_dir(path: str) -> str:
                return path if os.path.isdir(path) else snapshot_download(path)

            def load_repo_config_json(model_dir: str) -> dict[str, Any]:
                cfg_path = Path(model_dir) / "config.json"
                if not cfg_path.is_file():
                    raise FileNotFoundError(f"Missing config.json in model dir: {model_dir}")
                return json.loads(cfg_path.read_text(encoding="utf-8"))

            def safe_setattr(obj: Any, name: str, value: Any) -> None:
                try:
                    setattr(obj, name, value)
                except Exception:
                    try:
                        object.__setattr__(obj, name, value)
                    except Exception:
                        pass

            def unwrap_policy_cfg(obj: Any) -> Any:
                if hasattr(obj, "policy"):
                    return getattr(obj, "policy")
                if hasattr(obj, "config"):
                    return getattr(obj, "config")
                return obj

            def patch_cfg_from_repo_json(policy_cfg: Any, repo_cfg: dict[str, Any]) -> Any:
                for k, v in repo_cfg.items():
                    if k.startswith("_"):
                        continue
                    if hasattr(policy_cfg, k):
                        safe_setattr(policy_cfg, k, v)
                return policy_cfg

            def coerce_feature_type(value: Any) -> Any:
                if isinstance(value, FeatureType):
                    return value
                if isinstance(value, str):
                    key = value.strip().lower()
                    if key in ("visual", "image", "pixels", "rgb"):
                        return FeatureType.VISUAL
                    if key in ("state", "low_dim", "vector", "scalar"):
                        return getattr(FeatureType, "STATE", value)
                    if key == "action":
                        return getattr(FeatureType, "ACTION", value)
                return value

            def coerce_feature_spec(value: Any) -> Any:
                if hasattr(value, "type"):
                    if isinstance(getattr(value, "type"), str):
                        safe_setattr(value, "type", coerce_feature_type(getattr(value, "type")))
                    return value
                if isinstance(value, dict):
                    copied = dict(value)
                    copied["type"] = coerce_feature_type(copied.get("type"))
                    return copied
                return value

            def coerce_feature_maps(policy_cfg: Any) -> Any:
                for attr in ("input_features", "output_features"):
                    if hasattr(policy_cfg, attr):
                        mapping = getattr(policy_cfg, attr)
                        if isinstance(mapping, dict):
                            safe_setattr(policy_cfg, attr, {k: coerce_feature_spec(v) for k, v in mapping.items()})
                return policy_cfg

            def feature_type_name(value: Any) -> str:
                if hasattr(value, "name"):
                    return str(getattr(value, "name")).upper()
                return str(value).split(".")[-1].upper()

            def infer_observation_contract(policy_cfg: Any, fallback_camera_keys: list[str], fallback_state_key: str) -> tuple[list[str], str]:
                camera_keys = []
                state_key = str(fallback_state_key)
                input_features = getattr(policy_cfg, "input_features", None)
                if isinstance(input_features, dict):
                    for key, spec in input_features.items():
                        type_value = spec.get("type") if isinstance(spec, dict) else getattr(spec, "type", None)
                        type_name = feature_type_name(type_value)
                        key_str = str(key)
                        if type_name == "VISUAL" and key_str.startswith("observation.images."):
                            camera_keys.append(key_str)
                        elif type_name == "STATE" and key_str.startswith("observation."):
                            state_key = key_str
                    if not camera_keys:
                        for key in input_features:
                            key_str = str(key)
                            if key_str.startswith("observation.images."):
                                camera_keys.append(key_str)
                if not camera_keys:
                    camera_keys = [str(key) for key in fallback_camera_keys]
                return camera_keys, state_key

            conf.get_default().auth_token = ngrok_token
            tunnel = ngrok.connect(addr=port, proto="http")
            tunnel_url = tunnel.public_url

            policy_errors = []
            policy_source = None
            model_dir = None
            repo_cfg = None
            policy_candidates = []
            for candidate in [cfg.get("model_repo"), cfg.get("base_policy_path")]:
                if candidate and candidate not in policy_candidates:
                    policy_candidates.append(str(candidate))

            for candidate in policy_candidates:
                try:
                    maybe_model_dir = resolve_model_dir(candidate)
                    maybe_repo_cfg = load_repo_config_json(maybe_model_dir)
                    policy_source = candidate
                    model_dir = maybe_model_dir
                    repo_cfg = maybe_repo_cfg
                    break
                except Exception as exc:
                    policy_errors.append(f"{candidate}: {exc}")

            if policy_source is None or model_dir is None or repo_cfg is None:
                raise RuntimeError(
                    "Unable to resolve a policy source for Kaggle inference. Tried: " + "; ".join(policy_errors)
                )

            resolved_policy_type = str(repo_cfg.get("type", cfg.get("policy_type", "smolvla")))
            print(f"Loaded policy source: {policy_source} | type={resolved_policy_type}")
            policy_cfg_obj = make_policy_config(
                policy_type=resolved_policy_type,
                pretrained_path=model_dir,
                device=str(device),
            )
            policy_cfg = unwrap_policy_cfg(policy_cfg_obj)
            policy_cfg = patch_cfg_from_repo_json(policy_cfg, repo_cfg)
            if hasattr(policy_cfg, "pretrained_path"):
                safe_setattr(policy_cfg, "pretrained_path", model_dir)
            if hasattr(policy_cfg, "path"):
                safe_setattr(policy_cfg, "path", model_dir)
            if hasattr(policy_cfg, "device"):
                safe_setattr(policy_cfg, "device", str(device))
            if cfg.get("policy_n_action_steps") is not None and hasattr(policy_cfg, "n_action_steps"):
                safe_setattr(policy_cfg, "n_action_steps", int(cfg["policy_n_action_steps"]))
            policy_cfg = coerce_feature_maps(policy_cfg)

            policy = get_policy_class(policy_cfg.type).from_pretrained(
                model_dir,
                config=policy_cfg,
            )
            policy = policy.to(device)
            policy.eval()

            preprocessor, postprocessor = make_pre_post_processors(
                policy_cfg,
                pretrained_path=model_dir,
                preprocessor_overrides={"device_processor": {"device": device}},
                postprocessor_overrides={"device_processor": {"device": device}},
            )

            if hasattr(policy, "reset"):
                policy.reset()

            camera_keys, state_key = infer_observation_contract(
                policy_cfg,
                list(cfg["camera_keys"]),
                cfg["robot_state_key"],
            )
            print(f"Observation contract | cameras={camera_keys} state_key={state_key}")

            class ActRequest(BaseModel):
                observation: dict[str, Any]
                language: str = ""

            app = FastAPI(title="LeRobot Kaggle Policy Server")

            def decode_image(b64_str: str) -> np.ndarray:
                buf = base64.b64decode(b64_str)
                arr = np.frombuffer(buf, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            def build_observation(obs: dict[str, Any], language: str) -> dict[str, Any]:
                batch = {}
                for key in camera_keys:
                    if key in obs:
                        batch[key] = decode_image(obs[key])
                if state_key in obs:
                    batch[state_key] = np.asarray(obs[state_key], dtype=np.float32)
                if language:
                    batch["task"] = [language]
                return batch

            @app.get("/health")
            def health():
                return {
                    "status": "ok",
                    "device": str(device),
                    "model_repo": cfg["model_repo"],
                    "policy_type": resolved_policy_type,
                    "camera_keys": camera_keys,
                    "state_key": state_key,
                }

            @app.post("/reset")
            def reset_policy():
                if hasattr(policy, "reset"):
                    policy.reset()
                return {"status": "reset"}

            @app.post("/act")
            def act(req: ActRequest):
                try:
                    obs_t = build_observation(req.observation, req.language)
                    obs_t = preprocessor(obs_t)
                    with torch.inference_mode():
                        if use_amp:
                            with torch.autocast(device_type="cuda"):
                                action = policy.select_action(obs_t)
                        else:
                            action = policy.select_action(obs_t)
                    action = postprocessor(action)
                    if isinstance(action, dict) and "action" in action:
                        action = action["action"]
                    return {"action": action.squeeze(0).detach().cpu().tolist()}
                except Exception as exc:
                    raise HTTPException(status_code=500, detail=str(exc)) from exc

            api = HfApi(token=hf_token)
            api.create_repo(
                repo_id=cfg["tunnel_repo"],
                repo_type="dataset",
                exist_ok=True,
                private=bool(cfg["tunnel_private"]),
            )

            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
                f.write(tunnel_url)
                tmp_path = f.name

            api.upload_file(
                path_or_fileobj=tmp_path,
                path_in_repo="tunnel_url.txt",
                repo_id=cfg["tunnel_repo"],
                repo_type="dataset",
                commit_message="Publish Kaggle inference tunnel URL",
            )

            summary = {
                "model_repo": cfg["model_repo"],
                "tunnel_repo": cfg["tunnel_repo"],
                "server_url": tunnel_url,
                "device": str(device),
                "policy_type": resolved_policy_type,
                "camera_keys": camera_keys,
                "state_key": state_key,
            }
            Path("/kaggle/working/bridge_inference_summary.json").write_text(
                json.dumps(summary, indent=2),
                encoding="utf-8",
            )

            print(f"Public URL: {tunnel_url}")
            print(f"Health: {tunnel_url}/health")

            server_thread = threading.Thread(
                target=lambda: uvicorn.run(app, host="0.0.0.0", port=port, log_level="info"),
                daemon=True,
            )
            server_thread.start()

            while True:
                time.sleep(60)
            '''
        ),
    ]


def build_notebook(cfg: dict, mode: KernelMode) -> dict:
    payload = _runtime_payload(cfg, mode)
    cells = _training_cells(payload) if mode is KernelMode.TRAIN else _inference_cells(payload)
    return _notebook(cells)


def render_notebook(cfg: dict, mode: KernelMode, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook(cfg, mode)
    output_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return output_path
