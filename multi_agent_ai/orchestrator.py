from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from .agents import ExhibitHostTaskGroundingAgent
from .digital_twin_validator import DigitalTwinSceneValidationAgent
from .guarded_grasp import GuardedGraspRealExecutionAgent
from .policy_runner_tool import PolicyRunnerTool
from .schemas import GuardedProgramResult, PolicyRunResult, SceneValidationResult, TaskSelection
from .vision_servo_grasp import VisionServoGraspAgent


class ExhibitOrchestrator:
    """Controlled state-machine wrapper for the three agents."""

    def __init__(self, registry_path=None, model: str | None = None) -> None:
        self.host = ExhibitHostTaskGroundingAgent(registry_path=registry_path, model=model)
        self.scene_validator = DigitalTwinSceneValidationAgent(registry_path=registry_path)
        self.policy_runner = PolicyRunnerTool(registry_path=registry_path)
        self.guarded_grasp = GuardedGraspRealExecutionAgent(registry_path=registry_path)
        self.vision_servo = VisionServoGraspAgent(registry_path=registry_path)

    def classify(self, text: str) -> TaskSelection:
        return self.host.classify(text)

    def select_task_by_id(self, task_id: int) -> TaskSelection:
        return self.host.select_task_by_id(task_id)

    def scene_validation_required(self, runtime_mode: str = "real", layout_source: str | None = None) -> bool:
        return self.policy_runner.requires_scene_validation(runtime_mode, layout_source=layout_source)

    def validate_scene(self, selection: TaskSelection | None = None) -> SceneValidationResult:
        return self.scene_validator.validate(selection)

    def run_policy(
        self,
        selection: TaskSelection,
        *,
        dry_run: bool = False,
        device: str | None = None,
        runtime_mode: str = "real",
        layout_source: str | None = None,
        seed: int | None = None,
        episode_count: int | None = None,
        episode_trigger: str | None = None,
        save_mp4: bool = True,
        progress_callback: Callable[[str], None] | None = None,
    ) -> PolicyRunResult:
        return self.policy_runner.run(
            selection,
            dry_run=dry_run,
            device=device,
            runtime_mode=runtime_mode,
            layout_source=layout_source,
            seed=seed,
            episode_count=episode_count,
            episode_trigger=episode_trigger,
            save_mp4=save_mp4,
            progress_callback=progress_callback,
        )

    def prepare_guarded_grasp(
        self,
        policy_result: PolicyRunResult,
        *,
        correction_x_mm: float = 0.0,
        correction_y_mm: float = 0.0,
    ) -> GuardedProgramResult:
        if not policy_result.program_path:
            return GuardedProgramResult(status="blocked", message="Policy result has no exported .prog path.")
        return self.guarded_grasp.prepare(
            policy_result.program_path,
            actions_jsonl=policy_result.action_trace_path,
            correction_table_xy_m=(correction_x_mm / 1000.0, correction_y_mm / 1000.0),
        )

    def refresh_vision_servo(self, prepared: GuardedProgramResult) -> GuardedProgramResult:
        """Re-capture the camera + TCP TF and rewrite the guarded attempt/rejoin in place."""
        if prepared is None or prepared.status == "blocked" and not prepared.guarded_grasp_program:
            return prepared
        return self.vision_servo.refresh(prepared)

    def inspect_gripper_after_attempt(self) -> dict[str, Any]:
        return self.vision_servo.inspect_gripper_state()

    def run_autonomous_grasp_assist(
        self,
        prepared: GuardedProgramResult,
        *,
        ros_domain_id: int = 77,
        allow_real_execution: bool = False,
    ) -> GuardedProgramResult:
        return self.vision_servo.execute_autonomous_assist(
            prepared,
            ros_domain_id=ros_domain_id,
            allow_real_execution=allow_real_execution,
        )

    def run_demo_flow(
        self,
        text: str,
        *,
        dry_run: bool = False,
        run_policy: bool = False,
        validate_scene: bool | None = None,
        device: str | None = None,
        runtime_mode: str = "real",
        layout_source: str | None = None,
        seed: int | None = None,
        episode_count: int | None = None,
        episode_trigger: str | None = None,
        task_id: int | None = None,
        save_mp4: bool = True,
        prepare_guarded: bool = True,
        correction_x_mm: float = 0.0,
        correction_y_mm: float = 0.0,
        execute_real: bool = False,
        execute_postgrasp: bool = False,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        selection = self.select_task_by_id(task_id) if task_id is not None else self.classify(text)
        out["selection"] = selection.to_dict()
        if selection.intent != "robot_task":
            return out

        scene_required = self.scene_validation_required(runtime_mode, layout_source=layout_source)
        if validate_scene is None:
            validate_scene = scene_required if run_policy else False

        if not validate_scene and not run_policy:
            return out

        if validate_scene:
            scene = self.validate_scene(selection)
            out["scene_validation"] = scene.to_dict()
            if not scene.ok or not run_policy:
                return out

        policy = self.run_policy(
            selection,
            dry_run=dry_run,
            device=device,
            runtime_mode=runtime_mode,
            layout_source=layout_source,
            seed=seed,
            episode_count=episode_count,
            episode_trigger=episode_trigger,
            save_mp4=save_mp4,
        )
        out["policy_run"] = policy.to_dict()
        if policy.success and prepare_guarded:
            guarded = self.prepare_guarded_grasp(
                policy,
                correction_x_mm=correction_x_mm,
                correction_y_mm=correction_y_mm,
            )
            out["guarded_grasp"] = guarded.to_dict()
        return out


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic exhibit orchestrator for the UR5 capstone project.")
    parser.add_argument("--text", default="", help="Visitor utterance or question.")
    parser.add_argument("--task-id", type=int, choices=[0, 2], default=None, help="Run a supported demo task directly.")
    parser.add_argument("--registry", default=None, help="Optional task registry YAML path.")
    parser.add_argument("--model", default=None, help="Optional OpenAI model name. Uses OPENAI_MODEL when omitted.")
    parser.add_argument("--run-policy", action="store_true", help="Run policy after successful scene validation.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--real", action="store_true", help="Use real-table mode with ArUco scene validation.")
    mode_group.add_argument("--gazebo", action="store_true", help="Use Gazebo mode and auto-launch Gazebo through the Gazebo runner.")
    mode_group.add_argument("--sim", action="store_true", help="Use LIBERO simulation only; no Gazebo launch.")
    layout_group = parser.add_mutually_exclusive_group()
    layout_group.add_argument("--digital-twin", "--digital_twin", "--real-camera", action="store_true", help="Use real camera/digital-twin object placement.")
    layout_group.add_argument("--seed", type=int, default=None, help="Use seeded object placement; Gazebo/SIM do not use the digital twin.")
    parser.add_argument("--mp4-only", action="store_true", help="Run policy and save video/.prog only; skip guarded real-execution preparation.")
    parser.add_argument("--episode-count", type=int, default=None, help="Episode count for the underlying runner. Use 0 for persistent enter-trigger mode.")
    parser.add_argument("--episode-trigger", choices=["none", "enter"], default=None)
    parser.add_argument("--dry-run", action="store_true", help="Build commands but do not execute policy runner.")
    parser.add_argument("--device", default=None, help="Override policy device, e.g. cpu, cuda, cuda:0.")
    parser.add_argument("--correction-x-mm", type=float, default=0.0, help="Table-frame guarded grasp correction +x in mm.")
    parser.add_argument("--correction-y-mm", type=float, default=0.0, help="Table-frame guarded grasp correction +y in mm.")
    parser.add_argument("--execute-real", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--execute-postgrasp", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--validate-scene-only", action="store_true")
    args = parser.parse_args()

    orchestrator = ExhibitOrchestrator(registry_path=args.registry, model=args.model)
    runtime_mode = "gazebo" if args.gazebo else "sim" if args.sim else "real"
    layout_source = "real" if args.real or args.digital_twin else "seed" if args.seed is not None else None
    run_policy = bool(args.run_policy or args.mp4_only)
    if args.validate_scene_only:
        result = orchestrator.validate_scene(None)
        print(json.dumps(result.to_dict(), indent=2, default=_json_default))
        return
    if args.task_id is None and not args.text.strip():
        raise SystemExit("--text or --task-id is required unless --validate-scene-only is used.")
    if args.execute_real or args.execute_postgrasp:
        raise SystemExit(
            "--execute-real/--execute-postgrasp have been removed. "
            "The agent now generates .prog files only; run launch_all.sh manually and select latest_policy_actions_guarded.prog."
        )
    result = orchestrator.run_demo_flow(
        args.text,
        dry_run=args.dry_run,
        run_policy=run_policy,
        validate_scene=False if args.dry_run else None,
        device=args.device,
        runtime_mode=runtime_mode,
        layout_source=layout_source,
        seed=args.seed,
        episode_count=1 if args.mp4_only and args.episode_count is None else args.episode_count,
        episode_trigger=args.episode_trigger,
        task_id=args.task_id,
        save_mp4=True,
        prepare_guarded=not args.mp4_only,
        correction_x_mm=args.correction_x_mm,
        correction_y_mm=args.correction_y_mm,
        execute_real=args.execute_real,
        execute_postgrasp=args.execute_postgrasp,
    )
    print(json.dumps(result, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
