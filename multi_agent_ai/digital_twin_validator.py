from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .config import REPO_ROOT, ensure_output_dir, load_yaml, resolve_workspace_path
from .schemas import SceneValidationResult, TaskSelection


LEROBOT_SRC = REPO_ROOT / "lerobot" / "src"
if str(LEROBOT_SRC) not in sys.path and LEROBOT_SRC.exists():
    sys.path.insert(0, str(LEROBOT_SRC))


class DigitalTwinSceneValidationAgent:
    """Strict gate around the existing ArUco/tabletop digital twin."""

    def __init__(self, registry_path=None) -> None:
        self.registry = load_yaml(registry_path) if registry_path else load_yaml()
        self.cfg = dict(self.registry.get("scene_validation", {}))

    @staticmethod
    def _std_m(values: list[np.ndarray]) -> float:
        if len(values) <= 1:
            return 0.0
        arr = np.stack(values, axis=0).astype(np.float64)
        return float(np.max(np.std(arr, axis=0)))

    @staticmethod
    def _inside_bounds(xy: np.ndarray, bounds: dict[str, float], margin: float = 0.0) -> bool:
        x, y = float(xy[0]), float(xy[1])
        return (
            bounds["x_min"] + margin <= x <= bounds["x_max"] - margin
            and bounds["y_min"] + margin <= y <= bounds["y_max"] - margin
        )

    def _validate_geometry(
        self,
        detector: Any,
        result: Any,
        selection: TaskSelection | None,
        series: list[Any],
    ) -> SceneValidationResult:
        messages: list[str] = []
        warnings: list[str] = []
        metrics: dict[str, Any] = {}

        required_workspace = {int(v) for v in self.cfg.get("required_workspace_marker_ids", [0, 1, 2, 3])}
        required_bin_markers = {int(v) for v in self.cfg.get("required_bin_marker_ids", [10, 11])}
        detected_ids_best = {int(v) for v in result.runtime.detected_ids}
        detected_ids = set(detected_ids_best)
        for item in series:
            detected_ids.update(int(v) for v in item.runtime.detected_ids)
        workspace_used = {int(v) for v in result.runtime.workspace_used_ids}
        metrics["detected_marker_ids"] = sorted(detected_ids)
        metrics["detected_marker_ids_best_frame"] = sorted(detected_ids_best)
        metrics["workspace_marker_ids_used"] = sorted(workspace_used)

        missing_workspace = sorted(required_workspace - detected_ids)
        missing_bin_markers = sorted(required_bin_markers - detected_ids)
        if missing_workspace:
            messages.append(f"Workspace ArUco markers not fully visible: missing {missing_workspace}.")
        if len(workspace_used) < len(required_workspace):
            messages.append(
                "The homography did not use all workspace markers. Make all four table markers fully visible."
            )

        bins = result.runtime.bin_centers_board
        cubes = result.runtime.cube_centers_board
        required_bins = [str(v) for v in self.cfg.get("required_bins", [])]
        required_cubes = [str(v) for v in self.cfg.get("required_cubes", [])]
        bin_marker_to_name: dict[int, str] = {}
        try:
            for bin_name, meta in dict(detector.config["bins"]["definitions"]).items():
                bin_marker_to_name[int(dict(meta).get("marker_id"))] = str(bin_name)
        except Exception:
            bin_marker_to_name = {}
        if missing_bin_markers:
            missing_without_pose = [
                marker_id
                for marker_id in missing_bin_markers
                if bin_marker_to_name.get(marker_id) not in bins
            ]
            recovered = sorted(set(missing_bin_markers) - set(missing_without_pose))
            if recovered:
                warnings.append(
                    "Some bin ArUco IDs were not decoded in the sampled frames, "
                    f"but their bin centers were still recovered: {recovered}."
                )
            if missing_without_pose or bool(self.cfg.get("require_bin_markers_for_pass", False)):
                messages.append(f"Bin ArUco markers not fully visible: missing {missing_bin_markers}.")
        missing_bins = [name for name in required_bins if name not in bins]
        missing_cubes = [name for name in required_cubes if name not in cubes]
        if missing_bins:
            messages.append(f"Required bins were not detected: {missing_bins}.")
        if missing_cubes:
            messages.append(f"Required cubes were not detected: {missing_cubes}.")

        cube_bounds = detector._source_center_bounds_board("cube")
        bin_bounds = detector._source_center_bounds_board("bin")
        for name, xy in sorted(cubes.items()):
            if not self._inside_bounds(np.asarray(xy), cube_bounds):
                messages.append(f"Cube {name} is outside the allowed cube workspace bounds.")
        for name, xy in sorted(bins.items()):
            if not self._inside_bounds(np.asarray(xy), bin_bounds):
                messages.append(f"Bin {name} is outside the allowed bin workspace bounds.")

        max_std = float(self.cfg.get("max_position_std_m", 0.008))
        stability: dict[str, float] = {}
        all_names = sorted(set(required_bins + required_cubes))
        for name in all_names:
            values: list[np.ndarray] = []
            for item in series:
                source = item.runtime.bin_centers_board if name.startswith("sorting_bin_") else item.runtime.cube_centers_board
                if name in source:
                    values.append(np.asarray(source[name], dtype=np.float64).reshape(2))
            if values:
                std = self._std_m(values)
                stability[name] = std
                if std > max_std:
                    messages.append(f"{name} is unstable across frames: std={std * 1000.0:.1f} mm.")
        metrics["position_stability_m"] = stability

        min_cube_gap = float(self.cfg.get("min_source_cube_gap_m", 0.055))
        cube_items = sorted(cubes.items())
        for idx, (name_a, xy_a) in enumerate(cube_items):
            for name_b, xy_b in cube_items[idx + 1 :]:
                dist = float(np.linalg.norm(np.asarray(xy_a) - np.asarray(xy_b)))
                if dist < min_cube_gap:
                    messages.append(f"Cubes {name_a} and {name_b} are too close ({dist * 1000.0:.1f} mm).")

        min_cube_bin_gap = float(self.cfg.get("min_cube_bin_gap_m", 0.075))
        for cube_name, cube_xy in cubes.items():
            for bin_name, bin_xy in bins.items():
                dist = float(np.linalg.norm(np.asarray(cube_xy) - np.asarray(bin_xy)))
                if dist < min_cube_bin_gap:
                    warnings.append(f"{cube_name} is close to {bin_name} ({dist * 1000.0:.1f} mm).")

        if selection and selection.source_cube:
            source = selection.source_cube
            color = "red" if "red" in source else "green" if "green" in source else ""
            sibling = f"sorting_cube_{color}_2" if source.endswith("_1") and color else None
            if source not in cubes:
                messages.append(f"Selected source cube {source} was not detected.")
            elif sibling and sibling in cubes:
                # Table frame convention from DIGITAL_TWIN_SETUP: +y is away from the robot.
                source_y = float(np.asarray(cubes[source])[1])
                sibling_y = float(np.asarray(cubes[sibling])[1])
                if source_y > sibling_y + 0.005:
                    messages.append(
                        f"{source} is not the closest {color} cube to the robot. "
                        f"Move/swap the cubes so {source} is closer than {sibling}."
                    )

        metrics["bins_board_xy"] = {k: np.asarray(v).tolist() for k, v in sorted(bins.items())}
        metrics["cubes_board_xy"] = {k: np.asarray(v).tolist() for k, v in sorted(cubes.items())}

        status = "pass" if not messages else "fail"
        return SceneValidationResult(
            status=status,
            task_id=selection.task_id if selection else None,
            messages=messages or ["Scene validation passed."],
            warnings=warnings,
            layout_snapshot=dict(result.layout_snapshot),
            metrics=metrics,
        )

    def validate(self, selection: TaskSelection | None = None) -> SceneValidationResult:
        try:
            import cv2
            from lerobot.scripts.lerobot_sync_tabletop_digital_twin import (
                TabletopTwinDetector,
                _open_camera_from_config,
                _read_camera_frame,
                _save_image,
                load_twin_config,
            )
        except Exception as exc:
            return SceneValidationResult(
                status="blocked",
                task_id=selection.task_id if selection else None,
                messages=[f"Digital twin dependencies are not importable: {exc}"],
            )

        try:
            twin_cfg = load_twin_config(None)
            detector = TabletopTwinDetector(twin_cfg)
            cap = _open_camera_from_config(twin_cfg["camera"])
            results: list[Any] = []
            previous_xy = None
            previous_runtime = None
            try:
                warmup = max(1, int(twin_cfg["camera"].get("warmup_frames", 1)))
                for _ in range(warmup):
                    _read_camera_frame(cap, twin_cfg["camera"])
                frames = max(1, int(self.cfg.get("stability_frames", twin_cfg["camera"].get("snapshot_frames", 5))))
                for _ in range(frames):
                    frame = _read_camera_frame(cap, twin_cfg["camera"])
                    try:
                        result = detector.detect_layout(
                            frame,
                            previous_xy=previous_xy,
                            previous_runtime=previous_runtime,
                        )
                    except Exception:
                        continue
                    previous_xy = {
                        **{k: np.asarray(v, dtype=np.float64) for k, v in result.runtime.bin_centers_board.items()},
                        **{k: np.asarray(v, dtype=np.float64) for k, v in result.runtime.cube_centers_board.items()},
                    }
                    previous_runtime = result.runtime
                    results.append(result)
            finally:
                cap.release()

            if not results:
                return SceneValidationResult(
                    status="fail",
                    task_id=selection.task_id if selection else None,
                    messages=["No valid ArUco/tabletop detection could be produced from the camera feed."],
                )

            # Prefer the most complete frame, then validate stability across all successful frames.
            def score(item: Any) -> tuple[int, int, int]:
                return (
                    len(item.runtime.workspace_used_ids),
                    len(item.runtime.bin_centers_board),
                    len(item.runtime.cube_centers_board),
                )

            # Prefer the latest frame when completeness ties. The detector
            # carries previous_xy across the burst, so later complete frames
            # are the stabilized layout that the policy should receive.
            best = max(enumerate(results), key=lambda item: (*score(item[1]), item[0]))[1]
            validation = self._validate_geometry(detector, best, selection, results)

            overlay_path = resolve_workspace_path(self.cfg.get("overlay_path", "outputs/agentic_exhibit/latest_scene_overlay.jpg"))
            snapshot_path = resolve_workspace_path(self.cfg.get("snapshot_path", "outputs/agentic_exhibit/latest_layout_snapshot.json"))
            overlay_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            _save_image(overlay_path, best.overlay_bgr)
            snapshot_payload = {
                "layout_snapshot": best.layout_snapshot,
                "validation": validation.to_dict(),
            }
            snapshot_path.write_text(json.dumps(snapshot_payload, indent=2), encoding="utf-8")
            validation.overlay_path = str(overlay_path)
            validation.snapshot_path = str(snapshot_path)
            return validation
        except Exception as exc:
            return SceneValidationResult(
                status="fail",
                task_id=selection.task_id if selection else None,
                messages=[f"Scene validation failed: {exc}"],
            )
