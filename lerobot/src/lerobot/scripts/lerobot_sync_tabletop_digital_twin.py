#!/usr/bin/env python3

"""Synchronize an ArUco-tracked real tabletop with its simulation digital twin.

This module replaces the earlier click-four-corners prototype with an explicit
board configuration:

- Four fixed ArUco workspace markers define the table-frame geometry.
- Bin markers (IDs 10 / 11 / 12 by default) sit inside the bins and are visible from the camera.
- Cube centers are detected by color after masking the detected bins.
- The resulting layout is converted directly into simulation XY coordinates.

The same detection path is used by the standalone CLI and by the evaluators.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


# Edit these values directly. There is no external JSON config dependency.
TWIN_CONFIG: dict[str, Any] = {
    "camera": {
        "source_mode": "url",
        "stream_url": "http://192.168.0.46:8080/video",
        "device_index": 0,
        "backend": "any",
        "width": 1280,
        "height": 720,
        "fps": 30,
        "async_latest_frame": True,
        "latest_frame_timeout_sec": 3.0,
        "reader_poll_sleep_sec": 0.001,
        "ffmpeg_capture_options": "fflags;nobuffer|flags;low_delay|max_delay;0|probesize;32|analyzeduration;0",
        "flush_grabs_per_read": 2,
        "warmup_frames": 15,
        "snapshot_frames": 5,
        "rotate": 0,
        "flip": "none",
        "intrinsics_mode": "hfov",
        "hfov_deg": 58.0,
        "vfov_deg": None,
        "fx_px": None,
        "fy_px": None,
        "cx_px": None,
        "cy_px": None,
        "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "aruco": {
        "dictionary": "DICT_6X6_250",
        "workspace_marker_length_m": 0.057,
        "bin_marker_length_m": 0.038,
        "detection_passes": ["gray", "clahe", "r_clahe", "g_clahe"],
        "rescue_from_rejected_candidates": True,
        "rescue_max_candidates": 48,
        "rescue_warp_size_px": 240,
        "rescue_crop_margins_px": [0, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44],
        "rescue_padding_px": 20,
        "rescue_dedupe_center_radius_px": 12.0,
        "workspace_markers": {
            # Rectangular 54 cm x 50 cm workspace. The board frame origin is
            # marker 0. +x follows marker 0 -> marker 1, and +y follows
            # marker 0 -> marker 3.
            "0": {"role": "near_left", "x_m": 0.0, "y_m": 0.0},
            "1": {"role": "near_right", "x_m": 0.540000, "y_m": 0.0},
            "2": {"role": "far_right", "x_m": 0.540000, "y_m": 0.500000},
            "3": {"role": "far_left", "x_m": 0.0, "y_m": 0.500000},
        },
        # Fallback rectangular spacing used only if workspace_markers entries do
        # not provide explicit x_m/y_m coordinates.
        "workspace_marker_ids": {
            "near_left": 0,
            "near_right": 1,
            "far_right": 2,
            "far_left": 3,
        },
        "workspace_center_spacing_x_m": 0.540000,
        "workspace_center_spacing_y_m": 0.500000,
        "workspace_active_inset_x_m": 0.0,
        "workspace_active_inset_y_m": 0.0,
        "prefer_center_homography_when_all_markers_visible": True,
        "corner_refinement": "subpix",
        "minimum_visible_workspace_markers": 3,
        "adaptive_thresh_win_size_min": 3,
        "adaptive_thresh_win_size_max": 53,
        "adaptive_thresh_win_size_step": 4,
        "min_marker_perimeter_rate": 0.01,
        "max_marker_perimeter_rate": 4.0,
        "polygonal_approx_accuracy_rate": 0.05,
        "min_corner_distance_rate": 0.01,
        "min_distance_to_border_px": 1,
        "marker_mask_scale": 1.45,
        "marker_mask_padding_px": 10,
    },
    "libero": {
        "suite": "tri_color_cube_sorting",
        "task_id": 0,
        "seed": 0,
        # Map the calibrated board into legal object-center bounds derived from
        # a 54 cm x 50 cm placement footprint.
        "layout_bounds_mode": "manual",
        # Rotates the calibrated physical board frame into the LIBERO tabletop
        # frame. This is not the phone-image rotation; camera.rotate handles
        # the raw stream orientation before marker detection.
        "board_to_libero_rotation_deg": 270,
        "cube_layout_center_xy_m": [-0.11, -0.06],
        "bin_layout_center_xy_m": [-0.11, -0.06],
        "cube_layout_bounds_m": {
            "x_min": -0.3515,
            "x_max": 0.1315,
            "y_min": -0.2815,
            "y_max": 0.1615,
        },
        "bin_layout_bounds_m": {
            "x_min": -0.3050,
            "x_max": 0.0850,
            "y_min": -0.2350,
            "y_max": 0.1150,
        },
    },
    "source_layout": {
        # Full-board mode treats the measured marker-center rectangle as the
        # legal center-placement region for both cubes and bins.
        "mode": "full_board",
    },
    "bins": {
        "marker_placement": "inside_bin_floor",
        "center_estimation": "color_region",
        "default_outer_width_m": 0.150,
        "default_outer_depth_m": 0.150,
        "default_outer_height_m": 0.050,
        "marker_plane_z_m": 0.0,
        "fallback_to_color_regions": True,
        "fallback_min_blob_area_px": 12000.0,
        "front_edge_band_m": 0.012,
        "definitions": {
            "sorting_bin_red_1": {
                "marker_id": 10,
                "marker_center_offset_x_m": 0.0,
                "marker_center_offset_y_m": 0.0,
            },
            "sorting_bin_green_1": {
                "marker_id": 11,
                "marker_center_offset_x_m": 0.0,
                "marker_center_offset_y_m": 0.0,
            },
            "sorting_bin_blue_1": {
                "marker_id": 12,
                "marker_center_offset_x_m": 0.0,
                "marker_center_offset_y_m": 0.0,
            },
        },
    },
    "cubes": {
        "expected_per_color": 1,
        "min_blob_area_px": 180.0,
        "max_blob_area_px": 18000.0,
        "bin_mask_padding_px": 18,
        "bin_mask_camera_padding_px": 42,
        "bin_mask_camera_edge": "auto",
        "default_edge_size_m": 0.052,
        "center_estimation": "top_surface",
        "top_surface_center_method": "board_bbox",
        "top_surface_reference_edge": "auto",
        "top_surface_plane_z_m": 0.052,
        "front_edge_band_m": 0.010,
        "top_surface_height_fraction": 0.38,
        "top_surface_min_fraction": 0.22,
        "top_surface_camera_strip_fraction": 0.28,
        "top_surface_core_distance_fraction": 0.42,
        "top_surface_open_kernel_px": 5,
        "morph_kernel_px": 5,
        "morph_open_iterations": 2,
        "morph_close_iterations": 2,
        "rescue_min_blob_area_px": 120.0,
        "rescue_max_blob_area_px": 2500.0,
        "rescue_morph_kernel_px": 1,
        "rescue_morph_open_iterations": 0,
        "rescue_morph_close_iterations": 0,
        "rescue_dedupe_radius_m": 0.03,
        "hsv": {
            "red": [
                {"lower": [0, 90, 70], "upper": [12, 255, 255]},
                {"lower": [165, 90, 70], "upper": [180, 255, 255]},
            ],
            "green": [
                {"lower": [35, 70, 50], "upper": [90, 255, 255]},
            ],
            "blue": [
                {"lower": [95, 70, 50], "upper": [130, 255, 255]},
            ],
        },
    },
    "tracking": {
        "reuse_workspace_pose_after_first_detection": True,
        "workspace_redetect_every_n_frames": 12,
        "position_ema_alpha": 0.65,
        "position_outlier_jump_m": 0.080,
    },
    "outputs": {
        "layout_snapshot_json": "outputs/libero_tabletop_sync/layout_snapshot.json",
        "sync_log_jsonl": "outputs/libero_tabletop_sync/sync_log.jsonl",
        "calibration_overlay_image": "outputs/libero_tabletop_sync/calibration_overlay.jpg",
    },
}


def parse_bool(value: str | bool) -> bool:
    v = str(value).strip().lower()
    if v in {"1", "true", "t", "yes", "y"}:
        return True
    if v in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_twin_config(_config_path: str | Path | None = None) -> dict[str, Any]:
    return copy.deepcopy(TWIN_CONFIG)


def _aruco_create_detector_params(aruco_cfg: Mapping[str, Any]):
    if hasattr(cv2.aruco, "DetectorParameters_create"):
        params = cv2.aruco.DetectorParameters_create()
    elif hasattr(cv2.aruco, "DetectorParameters"):
        params = cv2.aruco.DetectorParameters()
    else:
        raise RuntimeError("OpenCV ArUco detector parameters API is not available in this environment.")
    refine = str(aruco_cfg.get("corner_refinement", "subpix")).lower()
    refine_map = {
        "none": cv2.aruco.CORNER_REFINE_NONE,
        "subpix": cv2.aruco.CORNER_REFINE_SUBPIX,
        "contour": cv2.aruco.CORNER_REFINE_CONTOUR,
        "apriltag": cv2.aruco.CORNER_REFINE_APRILTAG,
    }
    params.cornerRefinementMethod = refine_map.get(refine, cv2.aruco.CORNER_REFINE_SUBPIX)
    params.adaptiveThreshWinSizeMin = int(aruco_cfg.get("adaptive_thresh_win_size_min", 3))
    params.adaptiveThreshWinSizeMax = int(aruco_cfg.get("adaptive_thresh_win_size_max", 53))
    params.adaptiveThreshWinSizeStep = int(aruco_cfg.get("adaptive_thresh_win_size_step", 4))
    params.minMarkerPerimeterRate = float(aruco_cfg.get("min_marker_perimeter_rate", 0.01))
    params.maxMarkerPerimeterRate = float(aruco_cfg.get("max_marker_perimeter_rate", 4.0))
    params.polygonalApproxAccuracyRate = float(aruco_cfg.get("polygonal_approx_accuracy_rate", 0.05))
    params.minCornerDistanceRate = float(aruco_cfg.get("min_corner_distance_rate", 0.01))
    params.minDistanceToBorder = int(aruco_cfg.get("min_distance_to_border_px", 1))
    return params


def _aruco_create_marker_detector(dictionary: Any, detector_params: Any):
    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(dictionary, detector_params)
    return None


def _aruco_detect_markers(gray: np.ndarray, dictionary: Any, detector_params: Any, detector: Any = None):
    if hasattr(cv2.aruco, "detectMarkers"):
        return cv2.aruco.detectMarkers(gray, dictionary, parameters=detector_params)
    if detector is None:
        detector = _aruco_create_marker_detector(dictionary, detector_params)
    if detector is None:
        raise RuntimeError("OpenCV ArUco marker detector API is not available in this environment.")
    return detector.detectMarkers(gray)


def _aruco_create_board(obj_points: list[np.ndarray], dictionary: Any, ids_arr: np.ndarray):
    if hasattr(cv2.aruco, "Board_create"):
        return cv2.aruco.Board_create(obj_points, dictionary, ids_arr)
    if hasattr(cv2.aruco, "Board"):
        return cv2.aruco.Board(obj_points, dictionary, ids_arr)
    raise RuntimeError("OpenCV ArUco board API is not available in this environment.")


def _marker_perimeter_px(marker_corners: np.ndarray) -> float:
    pts = np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
    return float(cv2.arcLength(pts, True))


@dataclass
class DetectionRuntime:
    homography_img_to_board: np.ndarray
    homography_board_to_img: np.ndarray
    workspace_used_ids: list[int]
    workspace_polygon_px: np.ndarray
    board_rvec: np.ndarray | None
    board_tvec: np.ndarray | None
    bin_centers_board: dict[str, np.ndarray]
    cube_centers_board: dict[str, np.ndarray]
    cube_centers_px: dict[str, np.ndarray]
    cube_top_surface_contours_px: dict[str, np.ndarray]
    detected_ids: list[int]


@dataclass
class DetectionResult:
    layout_snapshot: dict[str, Any]
    overlay_bgr: np.ndarray
    runtime: DetectionRuntime


@dataclass
class LayoutObjectHandle:
    name: str
    body_id: int
    pose_mode: str
    qpos_adr: int | None
    dof_adr: int | None
    base_z: float
    base_quat: np.ndarray


@dataclass
class LayoutHandles:
    cube_names: list[str]
    bin_names: list[str]
    objects: dict[str, LayoutObjectHandle]


class LiberoObjectUpdater:
    def __init__(self, libero_env):
        self.libero_env = libero_env
        self.sim = libero_env._env.sim
        self.handles = self._build_layout_handles()

    def _build_layout_handles(self) -> LayoutHandles:
        sim = self.sim
        objects: dict[str, LayoutObjectHandle] = {}
        cube_names: list[str] = []
        bin_names: list[str] = []

        for bid in range(sim.model.nbody):
            bname = sim.model.body_id2name(bid)
            if not bname or not bname.endswith("_main"):
                continue
            if bname.startswith("sorting_cube_"):
                obj_name = bname[:-5]
                cube_names.append(obj_name)
            elif bname.startswith("sorting_bin_"):
                obj_name = bname[:-5]
                bin_names.append(obj_name)
            else:
                continue

            pose_mode = "body"
            qpos_adr: int | None = None
            dof_adr: int | None = None
            if int(sim.model.body_jntnum[bid]) > 0:
                jid = int(sim.model.body_jntadr[bid])
                jtype = int(sim.model.jnt_type[jid])
                if jtype == 0:
                    pose_mode = "qpos"
                    qpos_adr = int(sim.model.jnt_qposadr[jid])
                    dof_adr = int(sim.model.jnt_dofadr[jid])

            if pose_mode == "qpos":
                base_quat = np.asarray(sim.data.qpos[qpos_adr + 3 : qpos_adr + 7], dtype=np.float64).copy()
            else:
                base_quat = np.asarray(sim.model.body_quat[bid], dtype=np.float64).copy()
            if float(np.linalg.norm(base_quat)) < 1e-8:
                base_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            else:
                base_quat = base_quat / float(np.linalg.norm(base_quat))

            objects[obj_name] = LayoutObjectHandle(
                name=obj_name,
                body_id=bid,
                pose_mode=pose_mode,
                qpos_adr=qpos_adr,
                dof_adr=dof_adr,
                base_z=float(sim.data.body_xpos[bid][2]),
                base_quat=base_quat,
            )

        return LayoutHandles(cube_names=sorted(cube_names), bin_names=sorted(bin_names), objects=objects)

    def _set_object_xy(self, obj: LayoutObjectHandle, x: float, y: float) -> None:
        quat = obj.base_quat
        if obj.pose_mode == "qpos":
            assert obj.qpos_adr is not None
            self.sim.data.qpos[obj.qpos_adr : obj.qpos_adr + 3] = np.asarray([x, y, obj.base_z], dtype=np.float64)
            self.sim.data.qpos[obj.qpos_adr + 3 : obj.qpos_adr + 7] = quat
            if obj.dof_adr is not None:
                self.sim.data.qvel[obj.dof_adr : obj.dof_adr + 6] = 0.0
        else:
            self.sim.model.body_pos[obj.body_id, :3] = np.asarray([x, y, obj.base_z], dtype=np.float64)
            self.sim.model.body_quat[obj.body_id, :4] = quat

    def set_xy(self, object_name: str, xy: Sequence[float]) -> None:
        obj = self.handles.objects.get(object_name)
        if obj is None:
            return
        self._set_object_xy(obj, float(xy[0]), float(xy[1]))

    def forward(self) -> None:
        self.sim.forward()


def apply_layout_snapshot_to_libero_env(libero_env: Any, layout_snapshot: Mapping[str, Any]) -> None:
    updater = LiberoObjectUpdater(libero_env)
    for name, xy in dict(layout_snapshot.get("bins_xy", {})).items():
        updater.set_xy(str(name), xy)
    for name, xy in dict(layout_snapshot.get("cubes_xy", {})).items():
        updater.set_xy(str(name), xy)
    updater.forward()


class TabletopTwinDetector:
    def __init__(self, config: Mapping[str, Any]):
        self.config = copy.deepcopy(dict(config))
        self.dictionary = self._load_dictionary(str(self.config["aruco"]["dictionary"]))
        self.detector_params = _aruco_create_detector_params(self.config["aruco"])
        self.marker_detector = _aruco_create_marker_detector(self.dictionary, self.detector_params)
        self.workspace_marker_centers = self._workspace_marker_centers_by_id()
        self.workspace_marker_roles = self._workspace_marker_roles_by_id()
        self._frame_index = 0

    @staticmethod
    def _load_dictionary(name: str):
        if not hasattr(cv2.aruco, name):
            raise ValueError(f"Unsupported ArUco dictionary: {name}")
        return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))

    def _workspace_marker_roles_by_id(self) -> dict[int, str]:
        markers_cfg = self.config["aruco"].get("workspace_markers")
        if isinstance(markers_cfg, Mapping) and markers_cfg:
            out: dict[int, str] = {}
            for marker_id_str, meta in markers_cfg.items():
                marker_id = int(marker_id_str)
                role = str(dict(meta).get("role", "")).strip()
                if role:
                    out[marker_id] = role
            return out
        return {int(v): str(k) for k, v in dict(self.config["aruco"]["workspace_marker_ids"]).items()}

    def _workspace_marker_centers_by_id(self) -> dict[int, np.ndarray]:
        spacing_x = float(self.config["aruco"]["workspace_center_spacing_x_m"])
        spacing_y = float(self.config["aruco"]["workspace_center_spacing_y_m"])
        centers_by_role = {
            "near_left": np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
            "near_right": np.asarray([spacing_x, 0.0, 0.0], dtype=np.float32),
            "far_right": np.asarray([spacing_x, spacing_y, 0.0], dtype=np.float32),
            "far_left": np.asarray([0.0, spacing_y, 0.0], dtype=np.float32),
        }
        markers_cfg = self.config["aruco"].get("workspace_markers")
        if isinstance(markers_cfg, Mapping) and markers_cfg:
            out: dict[int, np.ndarray] = {}
            for marker_id_str, meta in markers_cfg.items():
                entry = dict(meta)
                marker_id = int(marker_id_str)
                if "x_m" in entry and "y_m" in entry:
                    out[marker_id] = np.asarray(
                        [float(entry["x_m"]), float(entry["y_m"]), 0.0],
                        dtype=np.float32,
                    )
                    continue
                role = str(entry.get("role", "")).strip()
                if role not in centers_by_role:
                    raise ValueError(
                        f"Workspace marker {marker_id} is missing x_m/y_m and has unsupported role '{role}'."
                    )
                out[marker_id] = centers_by_role[role].copy()
            return out

        ids_cfg = dict(self.config["aruco"]["workspace_marker_ids"])
        out: dict[int, np.ndarray] = {}
        for logical_name, marker_id in ids_cfg.items():
            if logical_name not in centers_by_role:
                raise ValueError(f"Unsupported workspace marker role: {logical_name}")
            out[int(marker_id)] = centers_by_role[logical_name].copy()
        return out

    def _workspace_marker_corners(self, center_xyz: np.ndarray) -> np.ndarray:
        half = 0.5 * float(self.config["aruco"]["workspace_marker_length_m"])
        cx, cy = float(center_xyz[0]), float(center_xyz[1])
        return np.asarray(
            [
                [cx - half, cy + half, 0.0],
                [cx + half, cy + half, 0.0],
                [cx + half, cy - half, 0.0],
                [cx - half, cy - half, 0.0],
            ],
            dtype=np.float32,
        )

    def active_workspace_bounds_board(self) -> dict[str, float]:
        inset_x = float(self.config["aruco"]["workspace_active_inset_x_m"])
        inset_y = float(self.config["aruco"]["workspace_active_inset_y_m"])
        centers_by_role: dict[str, np.ndarray] = {}
        for marker_id, role in self.workspace_marker_roles.items():
            center = self.workspace_marker_centers.get(int(marker_id))
            if center is not None:
                centers_by_role[str(role)] = np.asarray(center[:2], dtype=np.float64)
        if all(role in centers_by_role for role in ("near_left", "near_right", "far_left")):
            # The legal placement rectangle is defined by the robot-side edge
            # marker 0 -> marker 1 and the left-side depth marker 0 -> marker 3.
            # Marker 2 is still used for pose/homography consistency, but a
            # slightly skewed far-right measurement must not stretch the source
            # placement bounds and distort the LIBERO scaling.
            origin = centers_by_role["near_left"]
            near_right = centers_by_role["near_right"]
            far_left = centers_by_role["far_left"]
            x0, x1 = sorted((float(origin[0]), float(near_right[0])))
            y0, y1 = sorted((float(origin[1]), float(far_left[1])))
            return {
                "x_min": x0 + inset_x,
                "x_max": x1 - inset_x,
                "y_min": y0 + inset_y,
                "y_max": y1 - inset_y,
            }

        centers = np.asarray(
            [[float(v[0]), float(v[1])] for v in self.workspace_marker_centers.values()],
            dtype=np.float64,
        )
        x_min = float(np.min(centers[:, 0]))
        x_max = float(np.max(centers[:, 0]))
        y_min = float(np.min(centers[:, 1]))
        y_max = float(np.max(centers[:, 1]))
        return {
            "x_min": x_min + inset_x,
            "x_max": x_max - inset_x,
            "y_min": y_min + inset_y,
            "y_max": y_max - inset_y,
        }

    def _source_center_bounds_board(self, object_kind: str) -> dict[str, float]:
        override_key = "cube_center_bounds_m" if object_kind == "cube" else "bin_center_bounds_m"
        overrides = self.config.get("source_layout", {})
        mode = str(dict(overrides).get("mode", "auto_centered_from_libero_target")).strip().lower()
        if isinstance(overrides, Mapping) and override_key in overrides:
            bounds = {k: float(v) for k, v in dict(overrides[override_key]).items()}
            if bounds["x_max"] <= bounds["x_min"] or bounds["y_max"] <= bounds["y_min"]:
                raise RuntimeError(f"Configured source center bounds are invalid for {object_kind}: {bounds}")
            return bounds

        footprint = self.active_workspace_bounds_board()
        if mode == "full_board":
            return dict(footprint)

        if object_kind == "cube":
            half_x = 0.5 * float(self.config["cubes"]["default_edge_size_m"])
            half_y = 0.5 * float(self.config["cubes"]["default_edge_size_m"])
        elif object_kind == "bin":
            half_x = 0.5 * float(self.config["bins"]["default_outer_width_m"])
            half_y = 0.5 * float(self.config["bins"]["default_outer_depth_m"])
        else:
            raise ValueError(f"Unsupported source object kind: {object_kind}")

        libero = self._libero_bounds(object_kind)
        target_span_x = float(libero["x_max"] - libero["x_min"])
        target_span_y = float(libero["y_max"] - libero["y_min"])
        board_span_x = float(footprint["x_max"] - footprint["x_min"])
        board_span_y = float(footprint["y_max"] - footprint["y_min"])
        if target_span_x <= 0.0 or target_span_y <= 0.0:
            raise RuntimeError(f"Invalid LIBERO target bounds for {object_kind}: {libero}")
        if board_span_x < target_span_x or board_span_y < target_span_y:
            raise RuntimeError(
                f"Board footprint {board_span_x:.4f} x {board_span_y:.4f} is smaller than the "
                f"LIBERO target span {target_span_x:.4f} x {target_span_y:.4f} for {object_kind}."
            )
        margin_x = 0.5 * (board_span_x - target_span_x)
        margin_y = 0.5 * (board_span_y - target_span_y)
        bounds = {
            "x_min": footprint["x_min"] + margin_x,
            "x_max": footprint["x_max"] - margin_x,
            "y_min": footprint["y_min"] + margin_y,
            "y_max": footprint["y_max"] - margin_y,
        }
        if margin_x < half_x or margin_y < half_y:
            raise RuntimeError(
                f"Board margins are too small to keep the full {object_kind} footprint inside the marker rectangle. "
                f"Required at least ({half_x:.4f}, {half_y:.4f}) m, got ({margin_x:.4f}, {margin_y:.4f}) m."
            )
        if bounds["x_max"] <= bounds["x_min"] or bounds["y_max"] <= bounds["y_min"]:
            raise RuntimeError(
                f"Source center bounds collapsed for {object_kind}. "
                "The marker-center spacing is too small for the configured object size."
            )
        return bounds

    def _libero_bounds(self, object_kind: str) -> dict[str, float]:
        if object_kind == "cube":
            key = "cube_layout_bounds_m"
            center_key = "cube_layout_center_xy_m"
        elif object_kind == "bin":
            key = "bin_layout_bounds_m"
            center_key = "bin_layout_center_xy_m"
        else:
            raise ValueError(f"Unsupported LIBERO object kind: {object_kind}")
        libero_cfg = dict(self.config["libero"])
        mode = str(libero_cfg.get("layout_bounds_mode", "manual")).strip().lower()
        if mode == "auto_match_board_keep_centers":
            footprint = self.active_workspace_bounds_board()
            span_x = float(footprint["x_max"] - footprint["x_min"])
            span_y = float(footprint["y_max"] - footprint["y_min"])
            rotation_deg = int(libero_cfg.get("board_to_libero_rotation_deg", 0)) % 360
            if rotation_deg in {90, 270}:
                span_x, span_y = span_y, span_x
            center_xy = np.asarray(libero_cfg[center_key], dtype=np.float64).reshape(2)
            return {
                "x_min": float(center_xy[0] - 0.5 * span_x),
                "x_max": float(center_xy[0] + 0.5 * span_x),
                "y_min": float(center_xy[1] - 0.5 * span_y),
                "y_max": float(center_xy[1] + 0.5 * span_y),
            }
        return {k: float(v) for k, v in dict(libero_cfg[key]).items()}

    def _board_xy_to_libero_xy(self, xy_board: np.ndarray, *, object_kind: str) -> np.ndarray:
        bounds = self._source_center_bounds_board(object_kind)
        libero = self._libero_bounds(object_kind)
        src_center = np.asarray(
            [
                0.5 * (bounds["x_min"] + bounds["x_max"]),
                0.5 * (bounds["y_min"] + bounds["y_max"]),
            ],
            dtype=np.float64,
        )
        src_half = np.asarray(
            [
                0.5 * max(1e-9, bounds["x_max"] - bounds["x_min"]),
                0.5 * max(1e-9, bounds["y_max"] - bounds["y_min"]),
            ],
            dtype=np.float64,
        )
        tgt_center = np.asarray(
            [
                0.5 * (libero["x_min"] + libero["x_max"]),
                0.5 * (libero["y_min"] + libero["y_max"]),
            ],
            dtype=np.float64,
        )
        tgt_half = np.asarray(
            [
                0.5 * max(1e-9, libero["x_max"] - libero["x_min"]),
                0.5 * max(1e-9, libero["y_max"] - libero["y_min"]),
            ],
            dtype=np.float64,
        )

        uv = (np.asarray(xy_board, dtype=np.float64).reshape(2) - src_center) / src_half
        uv = np.clip(uv, -1.0, 1.0)
        rotation_deg = int(dict(self.config["libero"]).get("board_to_libero_rotation_deg", 0)) % 360
        if rotation_deg == 0:
            uv_rot = uv
        elif rotation_deg == 90:
            uv_rot = np.asarray([-uv[1], uv[0]], dtype=np.float64)
        elif rotation_deg == 180:
            uv_rot = -uv
        elif rotation_deg == 270:
            uv_rot = np.asarray([uv[1], -uv[0]], dtype=np.float64)
        else:
            raise ValueError(f"Unsupported board_to_libero_rotation_deg: {rotation_deg}")
        xy_lib = tgt_center + (uv_rot * tgt_half)
        x_lib = float(np.clip(xy_lib[0], libero["x_min"], libero["x_max"]))
        y_lib = float(np.clip(xy_lib[1], libero["y_min"], libero["y_max"]))
        return np.asarray([x_lib, y_lib], dtype=np.float64)

    def _board_xy_to_image(self, xy_points: np.ndarray, homography_board_to_img: np.ndarray) -> np.ndarray:
        pts2 = np.asarray(xy_points, dtype=np.float32)
        pts2 = pts2.reshape(-1, 1, 2)
        img_pts = cv2.perspectiveTransform(pts2, homography_board_to_img.astype(np.float64))
        return np.asarray(img_pts[:, 0, :], dtype=np.float32)

    def _camera_direction_unit_px(self, homography_board_to_img: np.ndarray) -> np.ndarray | None:
        bounds = self.active_workspace_bounds_board()
        center = np.asarray(
            [
                0.5 * (bounds["x_min"] + bounds["x_max"]),
                0.5 * (bounds["y_min"] + bounds["y_max"]),
            ],
            dtype=np.float32,
        )
        step_y = min(0.05, 0.25 * max(1e-6, bounds["y_max"] - bounds["y_min"]))
        y_probe = min(bounds["y_max"], float(center[1]) + float(step_y))
        if abs(y_probe - float(center[1])) < 1e-6:
            return None
        pts_px = self._board_xy_to_image(
            np.asarray(
                [
                    center,
                    [float(center[0]), float(y_probe)],
                ],
                dtype=np.float32,
            ),
            homography_board_to_img,
        )
        vec = np.asarray(pts_px[1] - pts_px[0], dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            return None
        return vec / norm

    def _pixel_to_board_xy(self, px: Sequence[float], homography_img_to_board: np.ndarray) -> np.ndarray:
        pts = np.asarray(px, dtype=np.float32).reshape(1, 1, 2)
        board_pts = cv2.perspectiveTransform(pts, homography_img_to_board.astype(np.float64))
        return np.asarray(board_pts[0, 0, :], dtype=np.float64)

    def _camera_intrinsics(self, frame_shape: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        camera_cfg = dict(self.config["camera"])
        h = int(frame_shape[0])
        w = int(frame_shape[1])
        mode = str(camera_cfg.get("intrinsics_mode", "hfov")).strip().lower()
        cx = float(camera_cfg.get("cx_px")) if camera_cfg.get("cx_px") is not None else (0.5 * float(w - 1))
        cy = float(camera_cfg.get("cy_px")) if camera_cfg.get("cy_px") is not None else (0.5 * float(h - 1))
        if mode == "manual":
            fx = float(camera_cfg["fx_px"])
            fy = float(camera_cfg["fy_px"])
        else:
            hfov_deg = float(camera_cfg.get("hfov_deg", 58.0))
            fx = (0.5 * float(w)) / max(1e-6, np.tan(np.deg2rad(hfov_deg) * 0.5))
            vfov = camera_cfg.get("vfov_deg")
            if vfov is None:
                fy = fx
            else:
                fy = (0.5 * float(h)) / max(1e-6, np.tan(np.deg2rad(float(vfov)) * 0.5))
        camera_matrix = np.asarray(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.asarray(camera_cfg.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1, 1)
        return camera_matrix, dist_coeffs

    def _workspace_pnp_correspondences(
        self,
        corners: Sequence[np.ndarray],
        ids: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if ids is None or len(ids) == 0:
            raise RuntimeError("No workspace markers available for pose estimation.")
        obj_points: list[np.ndarray] = []
        img_points: list[np.ndarray] = []
        flat_ids = [int(v) for v in ids.reshape(-1).tolist()]
        for marker_id, marker_corners in zip(flat_ids, corners):
            center_xyz = self.workspace_marker_centers.get(int(marker_id))
            if center_xyz is None:
                continue
            obj_points.append(self._workspace_marker_corners(center_xyz))
            img_points.append(np.asarray(marker_corners, dtype=np.float32).reshape(4, 2))
        if not obj_points:
            raise RuntimeError("No matching workspace marker correspondences available for pose estimation.")
        return np.concatenate(obj_points, axis=0), np.concatenate(img_points, axis=0)

    def _estimate_board_pose(
        self,
        corners: Sequence[np.ndarray],
        ids: np.ndarray | None,
        frame_shape: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
        try:
            obj_points, img_points = self._workspace_pnp_correspondences(corners, ids)
        except Exception:
            return None, None
        if obj_points.shape[0] < 4:
            return None, None
        camera_matrix, dist_coeffs = self._camera_intrinsics(frame_shape)
        ok, rvec, tvec = cv2.solvePnP(
            obj_points.astype(np.float64),
            img_points.astype(np.float64),
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None, None
        return np.asarray(rvec, dtype=np.float64).reshape(3, 1), np.asarray(tvec, dtype=np.float64).reshape(3, 1)

    def _pixel_to_board_xy_at_plane_z(
        self,
        px: Sequence[float],
        *,
        plane_z_m: float,
        frame_shape: Sequence[int],
        board_rvec: np.ndarray | None,
        board_tvec: np.ndarray | None,
    ) -> np.ndarray | None:
        if board_rvec is None or board_tvec is None:
            return None
        camera_matrix, _dist_coeffs = self._camera_intrinsics(frame_shape)
        uv1 = np.asarray([float(px[0]), float(px[1]), 1.0], dtype=np.float64)
        ray_cam = np.linalg.inv(camera_matrix) @ uv1
        rot_board_to_cam, _ = cv2.Rodrigues(np.asarray(board_rvec, dtype=np.float64).reshape(3, 1))
        rot_cam_to_board = rot_board_to_cam.T
        camera_center_board = -(rot_cam_to_board @ np.asarray(board_tvec, dtype=np.float64).reshape(3))
        ray_dir_board = rot_cam_to_board @ ray_cam
        denom = float(ray_dir_board[2])
        if abs(denom) < 1e-9:
            return None
        scale = (float(plane_z_m) - float(camera_center_board[2])) / denom
        if scale <= 0.0:
            return None
        point_board = camera_center_board + (scale * ray_dir_board)
        return np.asarray(point_board[:2], dtype=np.float64)

    def _points_to_board_xy_at_plane_z(
        self,
        pts_px: np.ndarray,
        *,
        plane_z_m: float,
        frame_shape: Sequence[int],
        board_rvec: np.ndarray | None,
        board_tvec: np.ndarray | None,
    ) -> np.ndarray:
        out: list[np.ndarray] = []
        pts2 = np.asarray(pts_px, dtype=np.float64).reshape(-1, 2)
        for px in pts2:
            xy = self._pixel_to_board_xy_at_plane_z(
                px,
                plane_z_m=plane_z_m,
                frame_shape=frame_shape,
                board_rvec=board_rvec,
                board_tvec=board_tvec,
            )
            if xy is not None:
                out.append(xy)
        if not out:
            return np.zeros((0, 2), dtype=np.float64)
        return np.asarray(out, dtype=np.float64)

    @staticmethod
    def _translate_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
        out = np.zeros_like(mask)
        h, w = mask.shape[:2]
        src_x0 = max(0, -dx)
        src_x1 = min(w, w - dx) if dx >= 0 else w
        src_y0 = max(0, -dy)
        src_y1 = min(h, h - dy) if dy >= 0 else h
        dst_x0 = max(0, dx)
        dst_y0 = max(0, dy)
        width = src_x1 - src_x0
        height = src_y1 - src_y0
        if width <= 0 or height <= 0:
            return out
        out[dst_y0 : dst_y0 + height, dst_x0 : dst_x0 + width] = mask[src_y0:src_y1, src_x0:src_x1]
        return out

    @staticmethod
    def _polygon_centroid_xy(points_xy: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] == 0:
            raise RuntimeError("Cannot compute a polygon centroid from an empty point set.")
        if pts.shape[0] < 3:
            return np.mean(pts, axis=0)
        x = pts[:, 0]
        y = pts[:, 1]
        x2 = np.roll(x, -1)
        y2 = np.roll(y, -1)
        cross = (x * y2) - (x2 * y)
        area2 = float(np.sum(cross))
        if abs(area2) <= 1e-9:
            return np.mean(pts, axis=0)
        cx = np.sum((x + x2) * cross) / (3.0 * area2)
        cy = np.sum((y + y2) * cross) / (3.0 * area2)
        return np.asarray([cx, cy], dtype=np.float64)

    def _stabilize_positions(
        self,
        current_xy: Mapping[str, np.ndarray],
        previous_xy: Mapping[str, np.ndarray] | None,
    ) -> dict[str, np.ndarray]:
        if not current_xy:
            return {}
        previous_xy = previous_xy or {}
        alpha = float(self.config.get("tracking", {}).get("position_ema_alpha", 1.0))
        alpha = min(max(alpha, 0.0), 1.0)
        outlier_jump = float(self.config.get("tracking", {}).get("position_outlier_jump_m", 0.08))
        out: dict[str, np.ndarray] = {}
        for name, xy in current_xy.items():
            curr = np.asarray(xy, dtype=np.float64)
            prev = previous_xy.get(name)
            if prev is None or alpha >= 0.999:
                out[name] = curr
                continue
            prev_xy_arr = np.asarray(prev, dtype=np.float64)
            if float(np.linalg.norm(curr - prev_xy_arr)) > outlier_jump:
                out[name] = curr
                continue
            out[name] = (alpha * curr) + ((1.0 - alpha) * prev_xy_arr)
        return out

    def _marker_detection_variants(self, frame_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        channels = cv2.split(frame_bgr)
        variants_map: dict[str, np.ndarray] = {
            "gray": gray,
            "clahe": clahe.apply(gray),
            "r": channels[2],
            "g": channels[1],
            "b": channels[0],
            "r_clahe": clahe.apply(channels[2]),
            "g_clahe": clahe.apply(channels[1]),
            "b_clahe": clahe.apply(channels[0]),
        }
        names = list(self.config["aruco"].get("detection_passes", ["gray", "clahe"]))
        out: list[tuple[str, np.ndarray]] = []
        seen: set[str] = set()
        for name in names:
            key = str(name).strip().lower()
            if key in seen:
                continue
            img = variants_map.get(key)
            if img is None:
                continue
            seen.add(key)
            out.append((key, img))
        if not out:
            out.append(("gray", gray))
        return out

    @staticmethod
    def _candidate_center_px(marker_corners: np.ndarray) -> np.ndarray:
        return np.asarray(marker_corners, dtype=np.float32).reshape(4, 2).mean(axis=0)

    def _decode_marker_from_candidate(self, frame_bgr: np.ndarray, candidate_corners: np.ndarray) -> tuple[int, np.ndarray] | None:
        warp_size = int(self.config["aruco"].get("rescue_warp_size_px", 240))
        crop_margins = [int(v) for v in self.config["aruco"].get("rescue_crop_margins_px", [0, 8, 12, 16, 20])]
        padding_px = int(self.config["aruco"].get("rescue_padding_px", 20))
        pts = np.asarray(candidate_corners, dtype=np.float32).reshape(4, 2)
        dst = np.asarray(
            [
                [0.0, 0.0],
                [float(warp_size - 1), 0.0],
                [float(warp_size - 1), float(warp_size - 1)],
                [0.0, float(warp_size - 1)],
            ],
            dtype=np.float32,
        )
        warp_h = cv2.getPerspectiveTransform(pts, dst)
        warped_bgr = cv2.warpPerspective(frame_bgr, warp_h, (warp_size, warp_size))
        for crop_px in crop_margins:
            crop_px = max(0, int(crop_px))
            if (2 * crop_px) >= min(warped_bgr.shape[:2]):
                continue
            roi = warped_bgr[crop_px : warp_size - crop_px, crop_px : warp_size - crop_px]
            if roi.size == 0:
                continue
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            for candidate in (gray, otsu):
                padded = cv2.copyMakeBorder(
                    candidate,
                    padding_px,
                    padding_px,
                    padding_px,
                    padding_px,
                    cv2.BORDER_CONSTANT,
                    value=255,
                )
                corners, ids, _ = _aruco_detect_markers(padded, self.dictionary, self.detector_params, self.marker_detector)
                if ids is None or len(ids) != 1:
                    continue
                marker_id = int(ids.reshape(-1)[0])
                decoded_corners = np.asarray(corners[0], dtype=np.float32).reshape(4, 2) - float(padding_px)
                decoded_corners += float(crop_px)
                inv_h = cv2.getPerspectiveTransform(dst, pts)
                remapped = cv2.perspectiveTransform(decoded_corners.reshape(-1, 1, 2), inv_h.astype(np.float64))[:, 0, :]
                return marker_id, np.asarray(remapped, dtype=np.float32).reshape(1, 4, 2)
        return None

    def _rescue_rejected_markers(
        self,
        frame_bgr: np.ndarray,
        rejected_candidates: Sequence[np.ndarray],
        *,
        known_by_id: Mapping[int, np.ndarray],
    ) -> dict[int, np.ndarray]:
        if not parse_bool(self.config["aruco"].get("rescue_from_rejected_candidates", True)):
            return {}
        max_candidates = max(0, int(self.config["aruco"].get("rescue_max_candidates", 24)))
        dedupe_radius_px = float(self.config["aruco"].get("rescue_dedupe_center_radius_px", 12.0))
        required_ids = set(self.workspace_marker_centers.keys())
        required_ids.update(int(meta["marker_id"]) for meta in dict(self.config["bins"]["definitions"]).values())
        unresolved_ids = required_ids.difference(int(v) for v in known_by_id.keys())
        if not unresolved_ids:
            return {}
        scored: list[tuple[float, np.ndarray]] = []
        for candidate in rejected_candidates:
            pts = np.asarray(candidate, dtype=np.float32).reshape(4, 2)
            area = abs(float(cv2.contourArea(pts)))
            if area <= 0.0:
                continue
            scored.append((area, pts.reshape(1, 4, 2)))
        scored.sort(key=lambda row: row[0], reverse=True)
        accepted_centers = [self._candidate_center_px(c) for c in known_by_id.values()]
        rescued: dict[int, np.ndarray] = {}
        considered_candidates = 0
        for _area, candidate in scored:
            center = self._candidate_center_px(candidate)
            if any(float(np.linalg.norm(center - prev)) <= dedupe_radius_px for prev in accepted_centers):
                continue
            considered_candidates += 1
            if considered_candidates > max_candidates:
                break
            decoded = self._decode_marker_from_candidate(frame_bgr, candidate)
            accepted_centers.append(center)
            if decoded is None:
                continue
            marker_id, remapped_corners = decoded
            if marker_id not in unresolved_ids and marker_id not in known_by_id:
                continue
            current = rescued.get(marker_id)
            if current is None or _marker_perimeter_px(remapped_corners) > _marker_perimeter_px(current):
                rescued[marker_id] = remapped_corners
            unresolved_ids.discard(marker_id)
            if not unresolved_ids:
                break
        return rescued

    def _detect_markers(self, frame_bgr: np.ndarray) -> tuple[list[np.ndarray], np.ndarray | None, list[np.ndarray]]:
        best_by_id: dict[int, np.ndarray] = {}
        rejected_all: list[np.ndarray] = []
        for _name, variant in self._marker_detection_variants(frame_bgr):
            corners, ids, rejected = _aruco_detect_markers(variant, self.dictionary, self.detector_params, self.marker_detector)
            rejected_all.extend(list(rejected))
            if ids is None or len(ids) == 0:
                continue
            flat_ids = [int(v) for v in ids.reshape(-1).tolist()]
            for marker_corners, marker_id in zip(corners, flat_ids):
                current = best_by_id.get(marker_id)
                if current is None or _marker_perimeter_px(marker_corners) > _marker_perimeter_px(current):
                    best_by_id[marker_id] = np.asarray(marker_corners, dtype=np.float32)
        rescued_by_id = self._rescue_rejected_markers(frame_bgr, rejected_all, known_by_id=best_by_id)
        for marker_id, marker_corners in rescued_by_id.items():
            current = best_by_id.get(marker_id)
            if current is None or _marker_perimeter_px(marker_corners) > _marker_perimeter_px(current):
                best_by_id[marker_id] = np.asarray(marker_corners, dtype=np.float32)
        if not best_by_id:
            return [], None, rejected_all
        ordered_ids = sorted(best_by_id.keys())
        corners_out = [best_by_id[mid] for mid in ordered_ids]
        ids_out = np.asarray(ordered_ids, dtype=np.int32).reshape(-1, 1)
        return corners_out, ids_out, rejected_all

    def _estimate_workspace_homography(
        self,
        corners: list[np.ndarray],
        ids: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        if ids is None or len(ids) == 0:
            raise RuntimeError("No ArUco markers detected in the frame.")
        flat_ids = [int(v) for v in ids.reshape(-1).tolist()]
        workspace_ids = sorted(mid for mid in flat_ids if mid in self.workspace_marker_centers)
        min_visible = int(self.config["aruco"].get("minimum_visible_workspace_markers", 3))
        if len(workspace_ids) < min_visible:
            raise RuntimeError(
                f"Failed to estimate workspace board pose. Need at least {min_visible} visible workspace markers."
            )
        corners_by_id = {
            int(marker_id): np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
            for marker_corners, marker_id in zip(corners, flat_ids)
        }
        prefer_centers = bool(self.config["aruco"].get("prefer_center_homography_when_all_markers_visible", True))
        if prefer_centers and all(marker_id in corners_by_id for marker_id in self.workspace_marker_centers):
            image_centers = []
            object_centers = []
            for marker_id in sorted(self.workspace_marker_centers):
                image_centers.append(np.mean(corners_by_id[marker_id], axis=0))
                object_centers.append(np.asarray(self.workspace_marker_centers[marker_id][:2], dtype=np.float32))
            image_points_center = np.asarray(image_centers, dtype=np.float32).reshape(-1, 2)
            object_points_center = np.asarray(object_centers, dtype=np.float32).reshape(-1, 2)
            homography_img_to_board, _ = cv2.findHomography(image_points_center, object_points_center, method=0)
            homography_board_to_img, _ = cv2.findHomography(object_points_center, image_points_center, method=0)
            if homography_img_to_board is not None and homography_board_to_img is not None:
                return homography_img_to_board, homography_board_to_img, workspace_ids

        object_points: list[np.ndarray] = []
        image_points: list[np.ndarray] = []
        for marker_corners, marker_id in zip(corners, flat_ids):
            if marker_id not in self.workspace_marker_centers:
                continue
            object_points.append(self._workspace_marker_corners(self.workspace_marker_centers[marker_id])[:, :2])
            image_points.append(np.asarray(marker_corners, dtype=np.float32).reshape(4, 2))
        if not object_points or not image_points:
            raise RuntimeError("Visible workspace markers did not produce any pose correspondences.")
        object_points_cat = np.concatenate(object_points, axis=0).astype(np.float32)
        image_points_cat = np.concatenate(image_points, axis=0).astype(np.float32)
        homography_img_to_board, _ = cv2.findHomography(image_points_cat, object_points_cat, method=0)
        if homography_img_to_board is None:
            raise RuntimeError("Failed to compute image-to-board homography from workspace markers.")
        homography_board_to_img, _ = cv2.findHomography(object_points_cat, image_points_cat, method=0)
        if homography_board_to_img is None:
            raise RuntimeError("Failed to compute board-to-image homography from workspace markers.")
        return homography_img_to_board, homography_board_to_img, workspace_ids

    def _detect_bin_centers_board(
        self,
        corners: list[np.ndarray],
        ids: np.ndarray | None,
        homography_img_to_board: np.ndarray,
        *,
        frame_shape: Sequence[int],
        board_rvec: np.ndarray | None,
        board_tvec: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        if ids is None or len(ids) == 0:
            return {}
        bin_cfg = dict(self.config["bins"])
        definitions = dict(bin_cfg["definitions"])
        flat_ids = [int(v) for v in ids.reshape(-1).tolist()]
        out: dict[str, np.ndarray] = {}
        marker_centers_px: dict[int, np.ndarray] = {}
        for marker_corners, marker_id in zip(corners, flat_ids):
            marker_centers_px[int(marker_id)] = np.asarray(marker_corners, dtype=np.float32).reshape(4, 2).mean(axis=0)
        for bin_name, meta_raw in definitions.items():
            meta = dict(meta_raw)
            marker_id = int(meta.get("marker_id"))
            marker_center_px = marker_centers_px.get(marker_id)
            if marker_center_px is None:
                continue
            marker_center_board = self._pixel_to_board_xy_at_plane_z(
                marker_center_px,
                plane_z_m=float(bin_cfg.get("marker_plane_z_m", 0.0)),
                frame_shape=frame_shape,
                board_rvec=board_rvec,
                board_tvec=board_tvec,
            )
            if marker_center_board is None:
                marker_center_board = self._pixel_to_board_xy(marker_center_px, homography_img_to_board)
            offset_x = float(meta.get("marker_center_offset_x_m", 0.0))
            offset_y = float(meta.get("marker_center_offset_y_m", 0.0))
            out[str(bin_name)] = np.asarray(
                [float(marker_center_board[0]) + offset_x, float(marker_center_board[1]) + offset_y],
                dtype=np.float64,
            )
        return out

    def _build_detected_marker_mask(self, frame_shape: tuple[int, int], corners: list[np.ndarray]) -> np.ndarray:
        pad_px = int(self.config["aruco"].get("marker_mask_padding_px", 0))
        scale = float(self.config["aruco"].get("marker_mask_scale", 1.0))
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        for marker_corners in corners:
            pts = np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
            center = np.mean(pts, axis=0, keepdims=True)
            poly = center + (pts - center) * max(1.0, scale)
            poly = np.asarray(poly, dtype=np.int32).reshape(4, 2)
            cv2.fillPoly(mask, [poly], color=255)
        if pad_px > 0:
            kernel = np.ones((max(1, pad_px), max(1, pad_px)), dtype=np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)
        return mask

    def _build_workspace_mask(self, frame_shape: tuple[int, int], homography_board_to_img: np.ndarray) -> np.ndarray:
        bounds = self.active_workspace_bounds_board()
        corners_xy = np.asarray(
            [
                [bounds["x_min"], bounds["y_min"]],
                [bounds["x_max"], bounds["y_min"]],
                [bounds["x_max"], bounds["y_max"]],
                [bounds["x_min"], bounds["y_max"]],
            ],
            dtype=np.float32,
        )
        polygon_px = self._board_xy_to_image(corners_xy, homography_board_to_img)
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [polygon_px.astype(np.int32)], color=255)
        return mask

    def _build_bin_mask(
        self,
        frame_shape: tuple[int, int],
        homography_board_to_img: np.ndarray,
        bin_centers_board: Mapping[str, np.ndarray],
        bin_contours_px: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        bin_cfg = dict(self.config["bins"])
        definitions = dict(bin_cfg["definitions"])
        pad_px = int(self.config["cubes"]["bin_mask_padding_px"])
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        for bin_name, center_xy in bin_centers_board.items():
            contour_px = None if bin_contours_px is None else bin_contours_px.get(bin_name)
            if contour_px is not None and len(contour_px) > 0:
                cv2.fillPoly(mask, [np.asarray(contour_px, dtype=np.int32)], color=255)
                continue
            meta = dict(definitions.get(bin_name, {}))
            width_m = float(meta.get("outer_width_m", bin_cfg["default_outer_width_m"]))
            depth_m = float(meta.get("outer_depth_m", bin_cfg["default_outer_depth_m"]))
            cx, cy = float(center_xy[0]), float(center_xy[1])
            rect_xy = np.asarray(
                [
                    [cx - (0.5 * width_m), cy - (0.5 * depth_m)],
                    [cx + (0.5 * width_m), cy - (0.5 * depth_m)],
                    [cx + (0.5 * width_m), cy + (0.5 * depth_m)],
                    [cx - (0.5 * width_m), cy + (0.5 * depth_m)],
                ],
                dtype=np.float32,
            )
            rect_px = self._board_xy_to_image(rect_xy, homography_board_to_img)
            cv2.fillPoly(mask, [rect_px.astype(np.int32)], color=255)
        if pad_px > 0:
            kernel = np.ones((max(1, pad_px), max(1, pad_px)), dtype=np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)
        directional_pad_px = int(self.config["cubes"].get("bin_mask_camera_padding_px", 0))
        camera_edge = str(self.config["cubes"].get("bin_mask_camera_edge", "auto")).strip().lower()
        if directional_pad_px > 0:
            camera_dir_px = self._camera_direction_unit_px(homography_board_to_img) if camera_edge == "auto" else None
            if camera_dir_px is not None:
                directional_mask = mask.copy()
                used_shifts: set[tuple[int, int]] = set()
                for offset in range(1, directional_pad_px + 1):
                    dx = int(round(float(camera_dir_px[0]) * float(offset)))
                    dy = int(round(float(camera_dir_px[1]) * float(offset)))
                    if dx == 0 and dy == 0:
                        continue
                    if (dx, dy) in used_shifts:
                        continue
                    used_shifts.add((dx, dy))
                    directional_mask = cv2.bitwise_or(directional_mask, self._translate_mask(mask, dx, dy))
                mask = directional_mask
            else:
                directional_mask = mask.copy()
                for offset in range(1, directional_pad_px + 1):
                    shifted = np.zeros_like(mask)
                    if camera_edge == "top":
                        shifted[:-offset, :] = mask[offset:, :]
                    elif camera_edge == "left":
                        shifted[:, :-offset] = mask[:, offset:]
                    elif camera_edge == "right":
                        shifted[:, offset:] = mask[:, :-offset]
                    else:
                        shifted[offset:, :] = mask[:-offset, :]
                    directional_mask = cv2.bitwise_or(directional_mask, shifted)
                mask = directional_mask
        return mask

    def _build_color_mask(
        self,
        frame_bgr: np.ndarray,
        color: str,
        workspace_mask: np.ndarray,
        bin_mask: np.ndarray,
        marker_mask: np.ndarray,
    ) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        ranges = list(dict(self.config["cubes"]["hsv"]).get(color, []))
        if not ranges:
            return np.zeros(hsv.shape[:2], dtype=np.uint8)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for r in ranges:
            lower = np.asarray(r["lower"], dtype=np.uint8)
            upper = np.asarray(r["upper"], dtype=np.uint8)
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
        mask = cv2.bitwise_and(mask, workspace_mask)
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(marker_mask))
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(bin_mask))
        return mask

    def _detect_color_blobs(
        self,
        frame_bgr: np.ndarray,
        color: str,
        workspace_mask: np.ndarray,
        bin_mask: np.ndarray,
        marker_mask: np.ndarray,
        *,
        min_area_px_override: float | None = None,
        max_area_px_override: float | None = None,
        morph_kernel_px_override: int | None = None,
        morph_open_iterations_override: int | None = None,
        morph_close_iterations_override: int | None = None,
    ) -> list[dict[str, Any]]:
        mask = self._build_color_mask(frame_bgr, color, workspace_mask, bin_mask, marker_mask)
        kernel_px = int(
            self.config["cubes"].get("morph_kernel_px", 5)
            if morph_kernel_px_override is None
            else morph_kernel_px_override
        )
        kernel_px = max(1, kernel_px)
        open_iters = int(
            self.config["cubes"].get("morph_open_iterations", 1)
            if morph_open_iterations_override is None
            else morph_open_iterations_override
        )
        close_iters = int(
            self.config["cubes"].get("morph_close_iterations", 2)
            if morph_close_iterations_override is None
            else morph_close_iterations_override
        )
        k = np.ones((kernel_px, kernel_px), dtype=np.uint8)
        if open_iters > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=open_iters)
        if close_iters > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=close_iters)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[dict[str, Any]] = []
        min_area_px = float(self.config["cubes"]["min_blob_area_px"]) if min_area_px_override is None else float(min_area_px_override)
        max_area_px = (
            float(self.config["cubes"].get("max_blob_area_px", 1.0e12))
            if max_area_px_override is None
            else float(max_area_px_override)
        )
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area_px or area > max_area_px:
                continue
            m = cv2.moments(contour)
            if float(m["m00"]) <= 1e-6:
                continue
            cx = float(m["m10"] / m["m00"])
            cy = float(m["m01"] / m["m00"])
            detections.append({"center_px": [cx, cy], "area_px": area, "contour": contour})
        detections.sort(key=lambda row: float(row["area_px"]), reverse=True)
        return detections

    def _split_merged_color_blobs(
        self,
        frame_bgr: np.ndarray,
        color: str,
        workspace_mask: np.ndarray,
        bin_mask: np.ndarray,
        marker_mask: np.ndarray,
        desired_count: int,
    ) -> list[np.ndarray]:
        if desired_count <= 1:
            return []
        base_mask = self._build_color_mask(frame_bgr, color, workspace_mask, bin_mask, marker_mask)
        kernel = np.ones((3, 3), dtype=np.uint8)
        min_area_px = float(self.config["cubes"].get("rescue_min_blob_area_px", 120.0))
        max_area_px = float(self.config["cubes"].get("max_blob_area_px", 1.0e12))
        best: list[np.ndarray] = []
        for erode_iters in range(1, 7):
            candidate = cv2.erode(base_mask, kernel, iterations=erode_iters)
            contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filtered = [
                np.asarray(c, dtype=np.int32)
                for c in contours
                if min_area_px <= float(cv2.contourArea(c)) <= max_area_px
            ]
            filtered.sort(key=lambda c: float(cv2.contourArea(c)), reverse=True)
            if len(filtered) > len(best):
                best = filtered
            if len(filtered) >= desired_count:
                return filtered[:desired_count]
        return best[:desired_count]

    def _split_blob_by_axis_projection(self, contour: np.ndarray) -> list[np.ndarray]:
        pts = np.asarray(contour, dtype=np.int32).reshape(-1, 2)
        x, y, w, h = cv2.boundingRect(pts)
        if w <= 4 or h <= 4:
            return []
        mask = np.zeros((h, w), dtype=np.uint8)
        shifted = pts.copy()
        shifted[:, 0] -= int(x)
        shifted[:, 1] -= int(y)
        cv2.fillPoly(mask, [shifted], color=255)
        split_on_x = w >= h
        occupancy = (
            np.sum(mask > 0, axis=0).astype(np.int32)
            if split_on_x
            else np.sum(mask > 0, axis=1).astype(np.int32)
        )
        if occupancy.size < 6:
            return []
        lo = max(1, int(round(0.25 * occupancy.size)))
        hi = min(occupancy.size - 2, int(round(0.75 * occupancy.size)))
        if hi <= lo:
            return []
        split_idx = lo + int(np.argmin(occupancy[lo : hi + 1]))
        part_a = np.zeros_like(mask)
        part_b = np.zeros_like(mask)
        if split_on_x:
            part_a[:, :split_idx] = mask[:, :split_idx]
            part_b[:, split_idx:] = mask[:, split_idx:]
        else:
            part_a[:split_idx, :] = mask[:split_idx, :]
            part_b[split_idx:, :] = mask[split_idx:, :]
        out: list[np.ndarray] = []
        for piece in (part_a, part_b):
            contours, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            c = max(contours, key=cv2.contourArea)
            c = np.asarray(c, dtype=np.int32).reshape(-1, 2)
            c[:, 0] += int(x)
            c[:, 1] += int(y)
            out.append(c.reshape(-1, 1, 2))
        return out

    def _estimate_front_edge_center_board(
        self,
        contour: np.ndarray,
        homography_img_to_board: np.ndarray,
        object_depth_m: float,
        front_edge_band_m: float,
        *,
        use_full_extent_x: bool = False,
    ) -> np.ndarray:
        pts_px = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
        pts_board = cv2.perspectiveTransform(pts_px.reshape(-1, 1, 2), homography_img_to_board.astype(np.float64))[:, 0, :]
        y_front = float(np.max(pts_board[:, 1]))
        band = max(1e-3, float(front_edge_band_m))
        front_pts = pts_board[pts_board[:, 1] >= (y_front - band)]
        if front_pts.shape[0] == 0:
            front_pts = pts_board
        x_pts = pts_board if use_full_extent_x else front_pts
        x_center = 0.5 * (float(np.min(x_pts[:, 0])) + float(np.max(x_pts[:, 0])))
        y_center = y_front - (0.5 * float(object_depth_m))
        return np.asarray([x_center, y_center], dtype=np.float64)

    def _contour_points_to_board_xy(
        self,
        contour: np.ndarray,
        homography_img_to_board: np.ndarray,
        *,
        plane_z_m: float | None,
        frame_shape: Sequence[int],
        board_rvec: np.ndarray | None,
        board_tvec: np.ndarray | None,
    ) -> np.ndarray:
        pts_px = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
        pts_board = np.empty((0, 2), dtype=np.float64)
        if plane_z_m is not None and abs(float(plane_z_m)) > 1e-6:
            pts_board = self._points_to_board_xy_at_plane_z(
                pts_px,
                plane_z_m=float(plane_z_m),
                frame_shape=frame_shape,
                board_rvec=board_rvec,
                board_tvec=board_tvec,
            )
        if pts_board.shape[0] < 3:
            pts_board = cv2.perspectiveTransform(
                pts_px.astype(np.float32).reshape(-1, 1, 2),
                homography_img_to_board.astype(np.float64),
            )[:, 0, :].astype(np.float64)
        return pts_board

    def _contour_center_board(
        self,
        contour: np.ndarray,
        homography_img_to_board: np.ndarray,
        *,
        plane_z_m: float | None,
        frame_shape: Sequence[int],
        board_rvec: np.ndarray | None,
        board_tvec: np.ndarray | None,
        method: str = "bbox",
    ) -> np.ndarray:
        pts_board = self._contour_points_to_board_xy(
            contour,
            homography_img_to_board,
            plane_z_m=plane_z_m,
            frame_shape=frame_shape,
            board_rvec=board_rvec,
            board_tvec=board_tvec,
        )
        if pts_board.shape[0] == 0:
            raise RuntimeError("Contour has no board-frame points.")
        method = str(method).strip().lower()
        if method in {"centroid", "polygon_centroid"} and pts_board.shape[0] >= 3:
            return self._polygon_centroid_xy(pts_board)
        return np.asarray(
            [
                0.5 * (float(np.min(pts_board[:, 0])) + float(np.max(pts_board[:, 0]))),
                0.5 * (float(np.min(pts_board[:, 1])) + float(np.max(pts_board[:, 1]))),
            ],
            dtype=np.float64,
        )

    def _estimate_top_surface_center_px(
        self,
        contour: np.ndarray,
        *,
        camera_dir_px: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        pts = np.asarray(contour, dtype=np.int32).reshape(-1, 2)
        x, y, w, h = cv2.boundingRect(pts)
        if w <= 0 or h <= 0:
            raise RuntimeError("Cube contour has an invalid bounding box.")

        contour_mask = np.zeros((h, w), dtype=np.uint8)
        shifted = pts.copy()
        shifted[:, 0] -= int(x)
        shifted[:, 1] -= int(y)
        cv2.fillPoly(contour_mask, [shifted], color=255)

        reference_edge = str(self.config["cubes"].get("top_surface_reference_edge", "auto")).strip().lower()
        height_fraction = float(self.config["cubes"].get("top_surface_height_fraction", 0.52))
        min_fraction = float(self.config["cubes"].get("top_surface_min_fraction", 0.28))
        strip_fraction = float(self.config["cubes"].get("top_surface_camera_strip_fraction", 0.28))
        core_fraction = float(self.config["cubes"].get("top_surface_core_distance_fraction", 0.42))
        height_fraction = min(max(height_fraction, 0.10), 0.95)
        min_fraction = min(max(min_fraction, 0.10), 0.95)
        strip_fraction = min(max(strip_fraction, 0.05), 0.80)
        core_fraction = min(max(core_fraction, 0.05), 0.95)
        band_extent = max(1, int(round(h * max(height_fraction, min_fraction))))

        top_mask = np.zeros_like(contour_mask)
        used_directional_strip = False
        if reference_edge == "auto" and camera_dir_px is not None:
            unit = np.asarray(camera_dir_px, dtype=np.float64).reshape(2)
            norm = float(np.linalg.norm(unit))
            if norm > 1e-6:
                unit = unit / norm
                ys, xs = np.nonzero(contour_mask > 0)
                if xs.size > 0:
                    coords = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
                    proj = coords @ unit
                    proj_min = float(np.min(proj))
                    proj_max = float(np.max(proj))
                    extent = proj_max - proj_min
                    if extent > 1e-6:
                        keep_threshold = proj_max - (strip_fraction * extent)
                        keep_mask = proj <= keep_threshold
                        keep_coords = coords[keep_mask]
                        if keep_coords.shape[0] >= 16:
                            top_mask[keep_coords[:, 1].astype(np.int32), keep_coords[:, 0].astype(np.int32)] = 255
                            used_directional_strip = True
        if not used_directional_strip:
            if reference_edge == "bottom":
                top_mask[max(0, h - band_extent) :, :] = contour_mask[max(0, h - band_extent) :, :]
            elif reference_edge == "left":
                band_extent = max(1, int(round(w * max(height_fraction, min_fraction))))
                top_mask[:, :band_extent] = contour_mask[:, :band_extent]
            elif reference_edge == "right":
                band_extent = max(1, int(round(w * max(height_fraction, min_fraction))))
                top_mask[:, max(0, w - band_extent) :] = contour_mask[:, max(0, w - band_extent) :]
            else:
                top_mask[:band_extent, :] = contour_mask[:band_extent, :]

        if np.count_nonzero(top_mask) > 0:
            dist = cv2.distanceTransform(top_mask, cv2.DIST_L2, 3)
            dist_max = float(np.max(dist))
            if dist_max > 1e-6:
                core_mask = np.where(dist >= (core_fraction * dist_max), 255, 0).astype(np.uint8)
                if np.count_nonzero(core_mask) >= 9:
                    top_mask = core_mask

        kernel_px = max(1, int(self.config["cubes"].get("top_surface_open_kernel_px", 3)))
        if kernel_px > 1:
            kernel = np.ones((kernel_px, kernel_px), dtype=np.uint8)
            top_mask = cv2.morphologyEx(top_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(top_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise RuntimeError("Top-surface filter removed the cube contour completely.")
        top_contour = max(contours, key=cv2.contourArea)
        moments = cv2.moments(top_contour)
        if float(moments["m00"]) <= 1e-6:
            raise RuntimeError("Top-surface contour has zero area.")

        cx = float(moments["m10"] / moments["m00"]) + float(x)
        cy = float(moments["m01"] / moments["m00"]) + float(y)
        top_contour_full = np.asarray(top_contour, dtype=np.int32).reshape(-1, 2)
        top_contour_full[:, 0] += int(x)
        top_contour_full[:, 1] += int(y)
        top_area_px = float(cv2.contourArea(top_contour))
        return np.asarray([cx, cy], dtype=np.float64), top_contour_full.reshape(-1, 1, 2), top_area_px

    def _estimate_cube_center(
        self,
        contour: np.ndarray,
        homography_img_to_board: np.ndarray,
        homography_board_to_img: np.ndarray,
        *,
        frame_shape: Sequence[int],
        board_rvec: np.ndarray | None,
        board_tvec: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        mode = str(self.config["cubes"].get("center_estimation", "top_surface")).strip().lower()
        if mode == "top_surface":
            center_px, top_contour_px, top_area_px = self._estimate_top_surface_center_px(
                contour,
                camera_dir_px=self._camera_direction_unit_px(homography_board_to_img),
            )
            plane_z_m = float(
                self.config["cubes"].get(
                    "top_surface_plane_z_m",
                    self.config["cubes"].get("default_edge_size_m", 0.052),
                )
            )
            top_xy = self._contour_points_to_board_xy(
                top_contour_px,
                homography_img_to_board,
                plane_z_m=plane_z_m,
                frame_shape=frame_shape,
                board_rvec=board_rvec,
                board_tvec=board_tvec,
            )
            center_method = str(self.config["cubes"].get("top_surface_center_method", "board_bbox")).strip().lower()
            if top_xy.shape[0] >= 3 and center_method in {"board_bbox", "bbox", "bounding_box"}:
                center_board = np.asarray(
                    [
                        0.5 * (float(np.min(top_xy[:, 0])) + float(np.max(top_xy[:, 0]))),
                        0.5 * (float(np.min(top_xy[:, 1])) + float(np.max(top_xy[:, 1]))),
                    ],
                    dtype=np.float64,
                )
            elif top_xy.shape[0] >= 3:
                center_board = self._polygon_centroid_xy(top_xy)
            else:
                center_board = self._pixel_to_board_xy_at_plane_z(
                    center_px,
                    plane_z_m=plane_z_m,
                    frame_shape=frame_shape,
                    board_rvec=board_rvec,
                    board_tvec=board_tvec,
                )
                if center_board is None:
                    center_board = self._pixel_to_board_xy(center_px, homography_img_to_board)
            return center_board, center_px, top_contour_px, top_area_px

        object_depth_m = float(self.config["cubes"].get("default_edge_size_m", 0.052))
        front_edge_band_m = float(self.config["cubes"].get("front_edge_band_m", 0.010))
        center_board = self._estimate_front_edge_center_board(
            contour,
            homography_img_to_board,
            object_depth_m,
            front_edge_band_m,
        )
        center_px = self._board_xy_to_image(
            np.asarray([center_board], dtype=np.float32),
            homography_board_to_img,
        )[0]
        return (
            center_board,
            np.asarray(center_px, dtype=np.float64),
            np.asarray(contour, dtype=np.int32),
            float(cv2.contourArea(np.asarray(contour, dtype=np.int32))),
        )

    def _detect_bin_regions(
        self,
        frame_bgr: np.ndarray,
        workspace_mask: np.ndarray,
        marker_mask: np.ndarray,
        homography_img_to_board: np.ndarray,
        homography_board_to_img: np.ndarray,
        existing_bin_centers: Mapping[str, np.ndarray],
        rejected_candidates: Sequence[np.ndarray],
        board_rvec: np.ndarray | None,
        board_tvec: np.ndarray | None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        out: dict[str, np.ndarray] = {}
        out_contours: dict[str, np.ndarray] = {}
        definitions = dict(self.config["bins"]["definitions"])
        bin_cfg = dict(self.config["bins"])
        min_area_px = float(bin_cfg.get("fallback_min_blob_area_px", 12000.0))
        band_m = float(bin_cfg.get("front_edge_band_m", 0.012))
        center_mode = str(bin_cfg.get("center_estimation", "color_region")).strip().lower()
        for color in ("red", "green"):
            bin_name = f"sorting_bin_{color}_1"
            meta = dict(definitions.get(bin_name, {}))
            offset = np.asarray(
                [
                    float(meta.get("marker_center_offset_x_m", 0.0)),
                    float(meta.get("marker_center_offset_y_m", 0.0)),
                ],
                dtype=np.float64,
            )
            contours = self._detect_color_blobs(
                frame_bgr=frame_bgr,
                color=color,
                workspace_mask=workspace_mask,
                bin_mask=np.zeros(frame_bgr.shape[:2], dtype=np.uint8),
                marker_mask=marker_mask,
                min_area_px_override=min_area_px,
                max_area_px_override=1.0e12,
            )
            candidates = [row for row in contours if float(row["area_px"]) >= min_area_px]
            if not candidates:
                continue
            if bin_name in existing_bin_centers:
                bin_center_px = self._board_xy_to_image(
                    np.asarray([existing_bin_centers[bin_name]], dtype=np.float32),
                    homography_board_to_img,
                )[0]
                contour = max(
                    candidates,
                    key=lambda row: float(
                        cv2.pointPolygonTest(
                            row["contour"],
                            (float(bin_center_px[0]), float(bin_center_px[1])),
                            True,
                        )
                    ),
                )["contour"]
                if center_mode in {"color_region", "color", "contour", "bbox"}:
                    center = self._contour_center_board(
                        contour,
                        homography_img_to_board,
                        plane_z_m=float(bin_cfg.get("marker_plane_z_m", 0.0)),
                        frame_shape=frame_bgr.shape,
                        board_rvec=board_rvec,
                        board_tvec=board_tvec,
                        method="bbox",
                    )
                else:
                    center = np.asarray(existing_bin_centers[bin_name], dtype=np.float64)
                out[bin_name] = center + offset
                out_contours[bin_name] = np.asarray(contour, dtype=np.int32)
                continue
            contour = np.asarray(candidates[0]["contour"], dtype=np.int32)
            out_contours[bin_name] = contour
            marker_center_px = self._find_marker_candidate_center_inside_contour(contour, rejected_candidates)
            if marker_center_px is not None:
                if center_mode in {"color_region", "color", "contour", "bbox"}:
                    center_xy = self._contour_center_board(
                        contour,
                        homography_img_to_board,
                        plane_z_m=float(bin_cfg.get("marker_plane_z_m", 0.0)),
                        frame_shape=frame_bgr.shape,
                        board_rvec=board_rvec,
                        board_tvec=board_tvec,
                        method="bbox",
                    )
                else:
                    center_xy = self._pixel_to_board_xy_at_plane_z(
                        marker_center_px,
                        plane_z_m=float(bin_cfg.get("marker_plane_z_m", 0.0)),
                        frame_shape=frame_bgr.shape,
                        board_rvec=board_rvec,
                        board_tvec=board_tvec,
                    )
                    if center_xy is None:
                        center_xy = self._pixel_to_board_xy(marker_center_px, homography_img_to_board)
                out[bin_name] = np.asarray(center_xy, dtype=np.float64) + offset
                continue
            if not parse_bool(self.config["bins"].get("fallback_to_color_regions", True)):
                continue
            depth_m = float(meta.get("outer_depth_m", bin_cfg["default_outer_depth_m"]))
            if center_mode in {"color_region", "color", "contour", "bbox"}:
                center = self._contour_center_board(
                    contour,
                    homography_img_to_board,
                    plane_z_m=float(bin_cfg.get("marker_plane_z_m", 0.0)),
                    frame_shape=frame_bgr.shape,
                    board_rvec=board_rvec,
                    board_tvec=board_tvec,
                    method="bbox",
                )
            else:
                center = self._estimate_front_edge_center_board(
                    contour,
                    homography_img_to_board,
                    depth_m,
                    band_m,
                    use_full_extent_x=True,
                )
            out[bin_name] = center + offset
        return out, out_contours

    @staticmethod
    def _find_marker_candidate_center_inside_contour(
        contour_px: np.ndarray,
        rejected_candidates: Sequence[np.ndarray],
    ) -> np.ndarray | None:
        contour = np.asarray(contour_px, dtype=np.int32).reshape(-1, 1, 2)
        best_center: np.ndarray | None = None
        best_area = -1.0
        for candidate in rejected_candidates:
            pts = np.asarray(candidate, dtype=np.float32).reshape(4, 2)
            center = pts.mean(axis=0)
            inside = cv2.pointPolygonTest(contour, (float(center[0]), float(center[1])), False)
            if inside < 0:
                continue
            area = abs(float(cv2.contourArea(pts)))
            if area > best_area:
                best_area = area
                best_center = np.asarray(center, dtype=np.float64)
        return best_center

    @staticmethod
    def _assign_cube_names(
        names: list[str],
        detections_xy: list[np.ndarray],
        previous_xy: Mapping[str, np.ndarray] | None,
    ) -> dict[str, np.ndarray]:
        if len(names) == 0 or len(detections_xy) == 0:
            return {}
        previous_xy = previous_xy or {}
        assigned: dict[str, np.ndarray] = {}
        dets = [np.asarray(x, dtype=np.float64) for x in detections_xy]
        if all(name in previous_xy for name in names):
            used: set[int] = set()
            for name in names:
                prev = np.asarray(previous_xy[name], dtype=np.float64)
                best_idx = -1
                best_dist = float("inf")
                for idx, det in enumerate(dets):
                    if idx in used:
                        continue
                    dist = float(np.linalg.norm(det - prev))
                    if dist < best_dist:
                        best_idx = idx
                        best_dist = dist
                if best_idx >= 0:
                    used.add(best_idx)
                    assigned[name] = dets[best_idx]
                else:
                    assigned[name] = prev
            return assigned
        ordered_names = sorted(names)
        # In this task suite, *_1 is the front / robot-closest cube and *_2 is
        # the rear / farther cube. The collector uses lower table-y as closer
        # to the robot, so preserve that semantic naming when the real camera
        # supplies unlabeled color blobs.
        ordered_dets = sorted(dets, key=lambda row: (float(row[1]), float(row[0])))
        for name, det in zip(ordered_names, ordered_dets):
            assigned[name] = det
        return assigned

    def _color_cube_names(self, color: str) -> list[str]:
        count = int(self.config["cubes"]["expected_per_color"])
        return [f"sorting_cube_{color}_{idx}" for idx in range(1, count + 1)]

    @staticmethod
    def _draw_text_block(
        image: np.ndarray,
        origin_xy: tuple[int, int],
        lines: Sequence[str],
        *,
        text_color: tuple[int, int, int],
        bg_color: tuple[int, int, int] = (25, 25, 25),
        font_scale: float = 0.42,
        thickness: int = 1,
    ) -> None:
        if not lines:
            return
        font = cv2.FONT_HERSHEY_SIMPLEX
        sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
        line_h = max(h for _, h in sizes) + 4
        width = max(w for w, _ in sizes) + 8
        height = line_h * len(lines) + 6
        x0 = int(origin_xy[0])
        y0 = int(origin_xy[1])
        x1 = min(image.shape[1] - 1, x0 + width)
        y1 = min(image.shape[0] - 1, y0 + height)
        x0 = max(0, x1 - width)
        y0 = max(0, y1 - height)
        cv2.rectangle(image, (x0, y0), (x1, y1), bg_color, -1)
        cv2.rectangle(image, (x0, y0), (x1, y1), text_color, 1)
        baseline_y = y0 + line_h
        for line in lines:
            cv2.putText(
                image,
                line,
                (x0 + 4, baseline_y),
                font,
                font_scale,
                text_color,
                thickness,
                cv2.LINE_AA,
            )
            baseline_y += line_h

    def _object_overlay_lines(
        self,
        *,
        name: str,
        board_xy: np.ndarray,
        libero_xy: Sequence[float],
    ) -> list[str]:
        return [
            name,
            f"board=({float(board_xy[0]):.3f}, {float(board_xy[1]):.3f})",
            f"libero=({float(libero_xy[0]):.3f}, {float(libero_xy[1]):.3f})",
        ]

    def _draw_status_panel(self, image: np.ndarray) -> None:
        board_bounds = self.active_workspace_bounds_board()
        cube_source_bounds = self._source_center_bounds_board("cube")
        bin_source_bounds = self._source_center_bounds_board("bin")
        cube_bounds = self._libero_bounds("cube")
        bin_bounds = self._libero_bounds("bin")
        board_span_x = float(board_bounds["x_max"] - board_bounds["x_min"])
        board_span_y = float(board_bounds["y_max"] - board_bounds["y_min"])
        lines = [
            (
                "board-footprint "
                f"[{board_bounds['x_min']:.3f},{board_bounds['x_max']:.3f}] x "
                f"[{board_bounds['y_min']:.3f},{board_bounds['y_max']:.3f}]"
            ),
            (
                "cube-source "
                f"[{cube_source_bounds['x_min']:.3f},{cube_source_bounds['x_max']:.3f}] x "
                f"[{cube_source_bounds['y_min']:.3f},{cube_source_bounds['y_max']:.3f}]"
            ),
            (
                "bin-source  "
                f"[{bin_source_bounds['x_min']:.3f},{bin_source_bounds['x_max']:.3f}] x "
                f"[{bin_source_bounds['y_min']:.3f},{bin_source_bounds['y_max']:.3f}]"
            ),
            (
                "cube-target "
                f"[{cube_bounds['x_min']:.3f},{cube_bounds['x_max']:.3f}] x "
                f"[{cube_bounds['y_min']:.3f},{cube_bounds['y_max']:.3f}]"
            ),
            (
                "bin-target  "
                f"[{bin_bounds['x_min']:.3f},{bin_bounds['x_max']:.3f}] x "
                f"[{bin_bounds['y_min']:.3f},{bin_bounds['y_max']:.3f}]"
            ),
            (
                "spacing "
                f"{board_span_x:.3f} x {board_span_y:.3f}"
            ),
            (
                "inset "
                f"{float(self.config['aruco']['workspace_active_inset_x_m']):.3f}, "
                f"{float(self.config['aruco']['workspace_active_inset_y_m']):.3f}"
            ),
            (
                "rot/camera "
                f"{int(dict(self.config['libero']).get('board_to_libero_rotation_deg', 0)) % 360} / "
                f"{int(dict(self.config['camera']).get('rotate', 0)) % 360}"
            ),
        ]
        self._draw_text_block(
            image,
            (8, 8),
            lines,
            text_color=(255, 255, 255),
            bg_color=(35, 35, 35),
            font_scale=0.42,
        )

    def _build_overlay(
        self,
        frame_bgr: np.ndarray,
        corners: list[np.ndarray],
        ids: np.ndarray | None,
        result: DetectionResult,
    ) -> np.ndarray:
        disp = frame_bgr.copy()
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(disp, corners, ids)
        cv2.polylines(disp, [result.runtime.workspace_polygon_px.astype(np.int32)], True, (255, 255, 255), 2)
        self._draw_status_panel(disp)
        for name, xy_px in result.runtime.cube_centers_px.items():
            p = tuple(int(v) for v in xy_px)
            color = (0, 0, 255) if "_red_" in name else (0, 255, 0)
            top_contour = result.runtime.cube_top_surface_contours_px.get(name)
            if top_contour is not None and len(top_contour) > 0:
                cv2.polylines(disp, [np.asarray(top_contour, dtype=np.int32)], True, color, 2)
            cv2.circle(disp, p, 7, color, -1)
            lines = self._object_overlay_lines(
                name=name,
                board_xy=result.runtime.cube_centers_board[name],
                libero_xy=result.layout_snapshot["cubes_xy"].get(name, (0.0, 0.0)),
            )
            self._draw_text_block(disp, (p[0] + 8, p[1] - 50), lines, text_color=color)
        for name, xy in result.runtime.bin_centers_board.items():
            bin_px = self._board_xy_to_image(
                np.asarray([xy], dtype=np.float32),
                result.runtime.homography_board_to_img,
            )[0]
            p = tuple(int(v) for v in bin_px)
            color = (0, 0, 255) if "_red_" in name else (0, 255, 0)
            cv2.circle(disp, p, 9, color, 2)
            lines = self._object_overlay_lines(
                name=name,
                board_xy=xy,
                libero_xy=result.layout_snapshot["bins_xy"].get(name, (0.0, 0.0)),
            )
            self._draw_text_block(disp, (p[0] + 8, p[1] + 6), lines, text_color=color)
        return disp

    def detect_layout(
        self,
        frame_bgr: np.ndarray,
        previous_xy: Mapping[str, np.ndarray] | None = None,
        previous_runtime: DetectionRuntime | None = None,
    ) -> DetectionResult:
        self._frame_index += 1
        corners, ids, rejected_candidates = self._detect_markers(frame_bgr)
        try:
            homography_img_to_board, homography_board_to_img, workspace_used_ids = self._estimate_workspace_homography(corners, ids)
        except Exception:
            if previous_runtime is None:
                raise
            homography_img_to_board = previous_runtime.homography_img_to_board.copy()
            homography_board_to_img = previous_runtime.homography_board_to_img.copy()
            workspace_used_ids = list(previous_runtime.workspace_used_ids)
        board_rvec, board_tvec = self._estimate_board_pose(corners, ids, frame_bgr.shape)
        if board_rvec is None or board_tvec is None:
            if previous_runtime is not None and previous_runtime.board_rvec is not None and previous_runtime.board_tvec is not None:
                board_rvec = previous_runtime.board_rvec.copy()
                board_tvec = previous_runtime.board_tvec.copy()
        marker_mask = self._build_detected_marker_mask(frame_bgr.shape, corners)

        workspace_mask = self._build_workspace_mask(frame_bgr.shape, homography_board_to_img)
        bin_centers_board = self._detect_bin_centers_board(
            corners,
            ids,
            homography_img_to_board,
            frame_shape=frame_bgr.shape,
            board_rvec=board_rvec,
            board_tvec=board_tvec,
        )
        color_bin_centers, bin_contours_px = self._detect_bin_regions(
            frame_bgr=frame_bgr,
            workspace_mask=workspace_mask,
            marker_mask=marker_mask,
            homography_img_to_board=homography_img_to_board,
            homography_board_to_img=homography_board_to_img,
            existing_bin_centers=bin_centers_board,
            rejected_candidates=rejected_candidates,
            board_rvec=board_rvec,
            board_tvec=board_tvec,
        )
        bin_centers_board.update(color_bin_centers)
        bin_centers_board = self._stabilize_positions(bin_centers_board, previous_xy)
        bin_mask = self._build_bin_mask(
            frame_bgr.shape,
            homography_board_to_img,
            bin_centers_board,
            bin_contours_px=bin_contours_px,
        )

        cube_centers_board: dict[str, np.ndarray] = {}
        cube_centers_px: dict[str, np.ndarray] = {}
        cube_top_surface_contours_px: dict[str, np.ndarray] = {}
        previous_xy = previous_xy or {}
        for color in ("red", "green"):
            detections = self._detect_color_blobs(frame_bgr, color, workspace_mask, bin_mask, marker_mask)
            expected_count = len(self._color_cube_names(color))
            det_entries = [
                {
                    "area_px": top_area_px,
                    "blob_area_px": float(det["area_px"]),
                    "xy_board": est_board,
                    "center_px": est_px,
                    "top_contour_px": est_top_contour,
                }
                for det in detections
                for est_board, est_px, est_top_contour, top_area_px in [
                    self._estimate_cube_center(
                        det["contour"],
                        homography_img_to_board,
                        homography_board_to_img,
                        frame_shape=frame_bgr.shape,
                        board_rvec=board_rvec,
                        board_tvec=board_tvec,
                    )
                ]
            ]
            if len(det_entries) < expected_count:
                projected_split_contours: list[np.ndarray] = []
                if len(detections) == 1 and expected_count == 2:
                    projected_split_contours = self._split_blob_by_axis_projection(detections[0]["contour"])
                dedupe_radius_m = float(self.config["cubes"].get("rescue_dedupe_radius_m", 0.03))
                for contour in projected_split_contours:
                    xy_board, center_px, top_contour_px, top_area_px = self._estimate_cube_center(
                        contour,
                        homography_img_to_board,
                        homography_board_to_img,
                        frame_shape=frame_bgr.shape,
                        board_rvec=board_rvec,
                        board_tvec=board_tvec,
                    )
                    if any(float(np.linalg.norm(xy_board - row["xy_board"])) < dedupe_radius_m for row in det_entries):
                        continue
                    det_entries.append(
                        {
                            "area_px": top_area_px,
                            "blob_area_px": float(cv2.contourArea(np.asarray(contour, dtype=np.int32))),
                            "xy_board": xy_board,
                            "center_px": center_px,
                            "top_contour_px": top_contour_px,
                        }
                    )
            if len(det_entries) < expected_count:
                rescue = self._detect_color_blobs(
                    frame_bgr,
                    color,
                    workspace_mask,
                    bin_mask,
                    marker_mask,
                    min_area_px_override=float(self.config["cubes"].get("rescue_min_blob_area_px", 120.0)),
                    max_area_px_override=float(self.config["cubes"].get("rescue_max_blob_area_px", 2500.0)),
                    morph_kernel_px_override=int(self.config["cubes"].get("rescue_morph_kernel_px", 1)),
                    morph_open_iterations_override=int(self.config["cubes"].get("rescue_morph_open_iterations", 0)),
                    morph_close_iterations_override=int(self.config["cubes"].get("rescue_morph_close_iterations", 0)),
                )
                dedupe_radius_m = float(self.config["cubes"].get("rescue_dedupe_radius_m", 0.03))
                for det in rescue:
                    xy_board, center_px, top_contour_px, top_area_px = self._estimate_cube_center(
                        det["contour"],
                        homography_img_to_board,
                        homography_board_to_img,
                        frame_shape=frame_bgr.shape,
                        board_rvec=board_rvec,
                        board_tvec=board_tvec,
                    )
                    if any(float(np.linalg.norm(xy_board - row["xy_board"])) < dedupe_radius_m for row in det_entries):
                        continue
                    det_entries.append(
                        {
                            "area_px": top_area_px,
                            "blob_area_px": float(det["area_px"]),
                            "xy_board": xy_board,
                            "center_px": center_px,
                            "top_contour_px": top_contour_px,
                        }
                    )
            if len(det_entries) < expected_count:
                split_contours = self._split_merged_color_blobs(
                    frame_bgr=frame_bgr,
                    color=color,
                    workspace_mask=workspace_mask,
                    bin_mask=bin_mask,
                    marker_mask=marker_mask,
                    desired_count=expected_count,
                )
                dedupe_radius_m = float(self.config["cubes"].get("rescue_dedupe_radius_m", 0.03))
                for contour in split_contours:
                    xy_board, center_px, top_contour_px, top_area_px = self._estimate_cube_center(
                        contour,
                        homography_img_to_board,
                        homography_board_to_img,
                        frame_shape=frame_bgr.shape,
                        board_rvec=board_rvec,
                        board_tvec=board_tvec,
                    )
                    if any(float(np.linalg.norm(xy_board - row["xy_board"])) < dedupe_radius_m for row in det_entries):
                        continue
                    det_entries.append(
                        {
                            "area_px": top_area_px,
                            "blob_area_px": float(cv2.contourArea(np.asarray(contour, dtype=np.int32))),
                            "xy_board": xy_board,
                            "center_px": center_px,
                            "top_contour_px": top_contour_px,
                        }
                    )
            det_entries.sort(key=lambda row: float(row["area_px"]), reverse=True)
            det_xy = [row["xy_board"] for row in det_entries[:expected_count]]
            assigned = self._assign_cube_names(self._color_cube_names(color), det_xy, previous_xy)
            for name, xy_board in assigned.items():
                matched_entry = min(
                    det_entries,
                    key=lambda row: float(np.linalg.norm(np.asarray(row["xy_board"], dtype=np.float64) - xy_board)),
                )
                cube_centers_board[name] = xy_board
                cube_centers_px[name] = np.asarray(matched_entry["center_px"], dtype=np.float64)
                cube_top_surface_contours_px[name] = np.asarray(matched_entry["top_contour_px"], dtype=np.int32)

        cube_centers_board = self._stabilize_positions(cube_centers_board, previous_xy)

        bins_xy_libero = {
            name: self._board_xy_to_libero_xy(xy, object_kind="bin").tolist()
            for name, xy in sorted(bin_centers_board.items())
        }
        cubes_xy_libero = {
            name: self._board_xy_to_libero_xy(xy, object_kind="cube").tolist()
            for name, xy in sorted(cube_centers_board.items())
        }
        workspace_bounds = self.active_workspace_bounds_board()
        workspace_polygon_px = self._board_xy_to_image(
            np.asarray(
                [
                    [workspace_bounds["x_min"], workspace_bounds["y_min"]],
                    [workspace_bounds["x_max"], workspace_bounds["y_min"]],
                    [workspace_bounds["x_max"], workspace_bounds["y_max"]],
                    [workspace_bounds["x_min"], workspace_bounds["y_max"]],
                ],
                dtype=np.float32,
            ),
            homography_board_to_img,
        )
        layout_snapshot = {
            "bins_xy": bins_xy_libero,
            "cubes_xy": cubes_xy_libero,
            "layout_meta": {
                "source": "aruco_real_twin",
                "generated_at_utc": _now_utc_iso(),
                "workspace_marker_ids_used": workspace_used_ids,
                "camera_source_mode": str(self.config["camera"]["source_mode"]),
                "camera_stream_url": str(self.config["camera"].get("stream_url", "")),
                "camera_rotate_deg": int(self.config["camera"].get("rotate", 0)),
                "workspace_markers_m": {
                    str(marker_id): {
                        "role": self.workspace_marker_roles.get(int(marker_id), ""),
                        "x_m": float(center[0]),
                        "y_m": float(center[1]),
                    }
                    for marker_id, center in sorted(self.workspace_marker_centers.items())
                },
                "workspace_active_inset_x_m": float(self.config["aruco"]["workspace_active_inset_x_m"]),
                "workspace_active_inset_y_m": float(self.config["aruco"]["workspace_active_inset_y_m"]),
                "workspace_marker_length_m": float(self.config["aruco"]["workspace_marker_length_m"]),
                "bin_marker_length_m": float(self.config["aruco"]["bin_marker_length_m"]),
                "bin_marker_placement": str(self.config["bins"].get("marker_placement", "inside_bin_floor")),
                "bin_center_estimation": str(self.config["bins"].get("center_estimation", "color_region")),
                "cube_center_estimation": str(self.config["cubes"].get("center_estimation", "top_surface")),
                "cube_top_surface_center_method": str(self.config["cubes"].get("top_surface_center_method", "board_bbox")),
                "source_layout_mode": str(dict(self.config.get("source_layout", {})).get("mode", "auto_centered_from_libero_target")),
                "libero_layout_mode": str(dict(self.config.get("libero", {})).get("layout_bounds_mode", "manual")),
                "board_to_libero_rotation_deg": int(dict(self.config.get("libero", {})).get("board_to_libero_rotation_deg", 0)) % 360,
                "source_cube_center_bounds_m": dict(self._source_center_bounds_board("cube")),
                "source_bin_center_bounds_m": dict(self._source_center_bounds_board("bin")),
                "libero_cube_layout_bounds_m": dict(self._libero_bounds("cube")),
                "libero_bin_layout_bounds_m": dict(self._libero_bounds("bin")),
            },
        }
        runtime = DetectionRuntime(
            homography_img_to_board=homography_img_to_board.copy(),
            homography_board_to_img=homography_board_to_img.copy(),
            workspace_used_ids=list(workspace_used_ids),
            workspace_polygon_px=workspace_polygon_px.copy(),
            board_rvec=(None if board_rvec is None else board_rvec.copy()),
            board_tvec=(None if board_tvec is None else board_tvec.copy()),
            bin_centers_board={k: v.copy() for k, v in bin_centers_board.items()},
            cube_centers_board={k: v.copy() for k, v in cube_centers_board.items()},
            cube_centers_px={k: v.copy() for k, v in cube_centers_px.items()},
            cube_top_surface_contours_px={k: v.copy() for k, v in cube_top_surface_contours_px.items()},
            detected_ids=[] if ids is None else [int(v) for v in ids.reshape(-1).tolist()],
        )
        result = DetectionResult(layout_snapshot=layout_snapshot, overlay_bgr=frame_bgr.copy(), runtime=runtime)
        result.overlay_bgr = self._build_overlay(frame_bgr, corners, ids, result)
        return result


def _camera_backend_constant(name: str) -> int:
    mapping = {
        "any": cv2.CAP_ANY,
        "ffmpeg": getattr(cv2, "CAP_FFMPEG", cv2.CAP_ANY),
        "images": getattr(cv2, "CAP_IMAGES", cv2.CAP_ANY),
        "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
        "gstreamer": getattr(cv2, "CAP_GSTREAMER", cv2.CAP_ANY),
    }
    key = str(name or "any").strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported camera backend: {name}")
    return int(mapping[key])


@dataclass
class CameraFrame:
    frame_bgr: np.ndarray
    captured_monotonic: float
    sequence: int


class LatestFrameCamera:
    """Continuously drain a camera/HTTP stream and expose only the newest frame."""

    def __init__(self, camera_cfg: Mapping[str, Any]):
        self.camera_cfg = camera_cfg
        self.cap = _open_camera_from_config(camera_cfg)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="latest-frame-camera", daemon=True)
        self._latest_frame: np.ndarray | None = None
        self._latest_monotonic = 0.0
        self._sequence = 0
        self._last_error: str | None = None
        self._reader_poll_sleep_sec = max(0.0, float(camera_cfg.get("reader_poll_sleep_sec", 0.001)))

    def start(self) -> "LatestFrameCamera":
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                with self._lock:
                    self._last_error = "camera read returned no frame"
                time.sleep(max(0.01, self._reader_poll_sleep_sec))
                continue
            try:
                oriented = _apply_frame_orientation(frame, self.camera_cfg)
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                time.sleep(max(0.01, self._reader_poll_sleep_sec))
                continue
            now = time.monotonic()
            with self._lock:
                self._latest_frame = oriented
                self._latest_monotonic = now
                self._sequence += 1
                self._last_error = None
            if self._reader_poll_sleep_sec > 0.0:
                time.sleep(self._reader_poll_sleep_sec)

    def wait_for_warmup(self, min_frames: int, timeout_sec: float) -> None:
        min_frames = max(1, int(min_frames))
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        while time.monotonic() < deadline:
            with self._lock:
                if self._sequence >= min_frames:
                    return
                last_error = self._last_error
            if last_error:
                logging.debug("Waiting for camera warmup after read issue: %s", last_error)
            time.sleep(0.01)
        with self._lock:
            seq = int(self._sequence)
            last_error = self._last_error
        raise RuntimeError(
            f"Camera warmup timed out after {timeout_sec:.1f}s "
            f"(frames={seq}, last_error={last_error or 'none'})."
        )

    def read_latest(self, timeout_sec: float) -> CameraFrame:
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_frame is not None:
                    return CameraFrame(
                        frame_bgr=self._latest_frame.copy(),
                        captured_monotonic=float(self._latest_monotonic),
                        sequence=int(self._sequence),
                    )
                last_error = self._last_error
            if last_error:
                logging.debug("Waiting for first camera frame after read issue: %s", last_error)
            time.sleep(0.005)
        with self._lock:
            last_error = self._last_error
        raise RuntimeError(f"No camera frame available yet (last_error={last_error or 'none'}).")

    def close(self) -> None:
        self._stop.set()
        try:
            self.cap.release()
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


def _apply_frame_orientation(frame_bgr: np.ndarray, camera_cfg: Mapping[str, Any]) -> np.ndarray:
    rotate = int(camera_cfg.get("rotate", 0))
    flip = str(camera_cfg.get("flip", "none")).lower()
    out = frame_bgr
    if rotate == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rotate == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotate not in {0, 90, 180, 270}:
        raise ValueError(f"Unsupported camera rotation: {rotate}")

    if flip == "none":
        return out
    if flip == "horizontal":
        return cv2.flip(out, 1)
    if flip == "vertical":
        return cv2.flip(out, 0)
    if flip == "both":
        return cv2.flip(out, -1)
    raise ValueError(f"Unsupported camera flip mode: {flip}")


def _open_camera_from_config(camera_cfg: Mapping[str, Any]) -> cv2.VideoCapture:
    source_mode = str(camera_cfg.get("source_mode", "device")).lower()
    backend = _camera_backend_constant(str(camera_cfg.get("backend", "any")))
    ffmpeg_options = str(camera_cfg.get("ffmpeg_capture_options", "") or "").strip()
    if source_mode == "url" and ffmpeg_options and "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = ffmpeg_options
    if source_mode == "device":
        cap = cv2.VideoCapture(int(camera_cfg.get("device_index", 0)), backend)
    elif source_mode == "url":
        stream_url = str(camera_cfg.get("stream_url", "")).strip()
        if not stream_url:
            raise ValueError("camera.stream_url is empty.")
        cap = cv2.VideoCapture(stream_url, backend)
    else:
        raise ValueError(f"Unsupported camera.source_mode: {source_mode}")
    width = int(camera_cfg.get("width", 0))
    height = int(camera_cfg.get("height", 0))
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
    except Exception:
        pass
    fps = float(camera_cfg.get("fps", 0.0) or 0.0)
    if fps > 0.0:
        cap.set(cv2.CAP_PROP_FPS, fps)
    if width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    if height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    if not cap.isOpened():
        source_desc = (
            f"url={camera_cfg.get('stream_url', '')}"
            if source_mode == "url"
            else f"device_index={int(camera_cfg.get('device_index', 0))}"
        )
        raise RuntimeError(
            f"Failed to open camera source. source_mode={source_mode} {source_desc} backend={camera_cfg.get('backend', 'any')}"
        )
    return cap


def _read_camera_frame(cap: cv2.VideoCapture, camera_cfg: Mapping[str, Any]) -> np.ndarray:
    flush_grabs = max(0, int(camera_cfg.get("flush_grabs_per_read", 0)))
    frame = None
    ok = False
    if flush_grabs > 0:
        for _ in range(flush_grabs):
            cap.grab()
        ok, frame = cap.retrieve()
    if not ok or frame is None:
        ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("Failed to read a frame from the camera source.")
    return _apply_frame_orientation(frame, camera_cfg)


def _capture_single_frame_from_config(config: Mapping[str, Any]) -> np.ndarray:
    cap = _open_camera_from_config(config["camera"])
    try:
        warmup = max(1, int(config["camera"].get("warmup_frames", 1)))
        frame = None
        for _ in range(warmup):
            frame = _read_camera_frame(cap, config["camera"])
        if frame is None:
            raise RuntimeError("Camera warmup did not produce a frame.")
        return frame
    finally:
        cap.release()


def _score_detection_result(result: DetectionResult) -> tuple[int, int, int]:
    return (
        int(len(result.runtime.workspace_used_ids)),
        int(len(result.runtime.bin_centers_board)),
        int(len(result.runtime.cube_centers_board)),
    )


def _capture_best_detection_from_config(
    config: Mapping[str, Any],
    *,
    previous_xy: Mapping[str, np.ndarray] | None = None,
) -> DetectionResult:
    cap = _open_camera_from_config(config["camera"])
    detector = TabletopTwinDetector(config)
    prev = {} if previous_xy is None else {k: np.asarray(v, dtype=np.float64) for k, v in previous_xy.items()}
    prev_runtime: DetectionRuntime | None = None
    best_result: DetectionResult | None = None
    best_score: tuple[int, int, int] | None = None
    try:
        warmup = max(1, int(config["camera"].get("warmup_frames", 1)))
        for _ in range(warmup):
            _read_camera_frame(cap, config["camera"])
        n_frames = max(1, int(config["camera"].get("snapshot_frames", 1)))
        for _ in range(n_frames):
            frame = _read_camera_frame(cap, config["camera"])
            try:
                result = detector.detect_layout(frame, previous_xy=prev, previous_runtime=prev_runtime)
            except Exception:
                continue
            prev = {
                **{k: np.asarray(v, dtype=np.float64) for k, v in result.runtime.bin_centers_board.items()},
                **{k: np.asarray(v, dtype=np.float64) for k, v in result.runtime.cube_centers_board.items()},
            }
            prev_runtime = result.runtime
            score = _score_detection_result(result)
            # Ties are intentionally won by later frames. The detector updates
            # previous_xy across the burst, so the later complete frame is the
            # more stable snapshot to inject into LIBERO.
            if best_result is None or score >= best_score:
                best_result = result
                best_score = score
        if best_result is None:
            raise RuntimeError("Failed to produce a valid digital-twin detection across the snapshot frame burst.")
        return best_result
    finally:
        cap.release()


def capture_layout_snapshot_from_camera_config(
    config_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
    previous_xy: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    _ = config_path
    _ = calibration_path
    config = load_twin_config(None)
    result = _capture_best_detection_from_config(config, previous_xy=previous_xy)
    return copy.deepcopy(result.layout_snapshot)


def capture_layout_snapshot_from_camera(previous_xy: Mapping[str, np.ndarray] | None = None) -> dict[str, Any]:
    return capture_layout_snapshot_from_camera_config(previous_xy=previous_xy)


def _save_layout_snapshot(path: str | Path, layout_snapshot: Mapping[str, Any]) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"layout_snapshot": layout_snapshot}
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def _save_image(path: str | Path, image_bgr: np.ndarray) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), image_bgr):
        raise RuntimeError(f"Failed to write image: {out}")
    return out


def _append_jsonl(path: str | Path, row: Mapping[str, Any]) -> None:
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(row)) + "\n")


def _print_setup(config: Mapping[str, Any]) -> str:
    detector = TabletopTwinDetector(config)
    bounds = detector.active_workspace_bounds_board()
    cube_source_bounds = detector._source_center_bounds_board("cube")
    bin_source_bounds = detector._source_center_bounds_board("bin")
    cube_bounds = detector._libero_bounds("cube")
    bin_bounds = detector._libero_bounds("bin")
    source_mode = str(dict(config.get("source_layout", {})).get("mode", "auto_centered_from_libero_target"))
    libero_mode = str(dict(config.get("libero", {})).get("layout_bounds_mode", "manual"))
    board_to_libero_rotation_deg = int(dict(config.get("libero", {})).get("board_to_libero_rotation_deg", 0)) % 360
    lines = [
        "Table frame:",
        "  origin: center of workspace marker 'near_left' (ID 0 by default)",
        "  +x: robot right",
        "  +y: away from robot toward camera",
        "",
        "Workspace marker centers in meters (table frame):",
    ]
    ordered_markers = sorted(
        ((role, marker_id) for marker_id, role in detector.workspace_marker_roles.items()),
        key=lambda row: ("near_left", "near_right", "far_right", "far_left").index(row[0]) if row[0] in {"near_left", "near_right", "far_right", "far_left"} else 99,
    )
    for logical_name, marker_id in ordered_markers:
        center = detector.workspace_marker_centers[marker_id]
        lines.append(f"  {logical_name} | id={marker_id} | x={center[0]:.4f} | y={center[1]:.4f}")
    lines.extend(
        [
            "",
            "Board footprint inside the marker rectangle:",
            f"  x_min={bounds['x_min']:.4f} | x_max={bounds['x_max']:.4f}",
            f"  y_min={bounds['y_min']:.4f} | y_max={bounds['y_max']:.4f}",
            "",
            f"Source layout mode: {source_mode}",
            f"LIBERO layout mode: {libero_mode}",
            f"Board->LIBERO rotation: {board_to_libero_rotation_deg} deg CCW",
            "",
            "Physical source center bounds used for board-frame object centers:",
            f"  cubes | x_min={cube_source_bounds['x_min']:.4f} | x_max={cube_source_bounds['x_max']:.4f} | y_min={cube_source_bounds['y_min']:.4f} | y_max={cube_source_bounds['y_max']:.4f}",
            f"  bins  | x_min={bin_source_bounds['x_min']:.4f} | x_max={bin_source_bounds['x_max']:.4f} | y_min={bin_source_bounds['y_min']:.4f} | y_max={bin_source_bounds['y_max']:.4f}",
            "",
            f"LIBERO target bounds ({libero_mode} mode):",
            f"  cubes | x_min={cube_bounds['x_min']:.4f} | x_max={cube_bounds['x_max']:.4f} | y_min={cube_bounds['y_min']:.4f} | y_max={cube_bounds['y_max']:.4f}",
            f"  bins  | x_min={bin_bounds['x_min']:.4f} | x_max={bin_bounds['x_max']:.4f} | y_min={bin_bounds['y_min']:.4f} | y_max={bin_bounds['y_max']:.4f}",
            "",
            "Bin marker assumptions:",
            f"  marker placement = {config['bins']['marker_placement']}",
            "  the marker is assumed parallel to the table plane and visible inside the bin",
        ]
    )
    for name, meta in dict(config["bins"]["definitions"]).items():
        lines.append(
            f"  {name} | marker_id={int(meta['marker_id'])} | width={float(meta.get('outer_width_m', config['bins']['default_outer_width_m'])):.3f} m | depth={float(meta.get('outer_depth_m', config['bins']['default_outer_depth_m'])):.3f} m | offset_x={float(meta.get('marker_center_offset_x_m', 0.0)):.3f} m | offset_y={float(meta.get('marker_center_offset_y_m', 0.0)):.3f} m"
        )
    return "\n".join(lines)


def _run_calibrate_insets_loop(
    base_config: Mapping[str, Any],
    *,
    step_mm: float,
    overlay_path: str | Path | None = None,
) -> None:
    frame = _capture_single_frame_from_config(base_config)
    original_x = float(base_config["aruco"]["workspace_active_inset_x_m"])
    original_y = float(base_config["aruco"]["workspace_active_inset_y_m"])
    trial_x = original_x
    trial_y = original_y
    win = "aruco_digital_twin_calibrate_insets"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    step_m = max(0.0005, float(step_mm) / 1000.0)
    try:
        while True:
            cfg = copy.deepcopy(dict(base_config))
            cfg["aruco"]["workspace_active_inset_x_m"] = max(0.0, trial_x)
            cfg["aruco"]["workspace_active_inset_y_m"] = max(0.0, trial_y)
            detector = TabletopTwinDetector(cfg)
            try:
                result = detector.detect_layout(frame)
                disp = result.overlay_bgr.copy()
            except Exception as exc:
                disp = frame.copy()
                cv2.putText(
                    disp,
                    str(exc),
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            help_lines = [
                f"inset_x={trial_x:.4f} m | inset_y={trial_y:.4f} m | step={step_m:.4f} m",
                "a/d: x inset -/+ | w/s: y inset -/+",
                "j/l: x inset -/+ 5x | i/k: y inset -/+ 5x",
                "r: reset | p: print current values | o: save overlay | q: quit",
            ]
            detector._draw_text_block(
                disp,
                (8, disp.shape[0] - 90),
                help_lines,
                text_color=(255, 255, 255),
                bg_color=(25, 25, 25),
                font_scale=0.44,
            )
            cv2.imshow(win, disp)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                trial_x = max(0.0, trial_x - step_m)
            elif key == ord("d"):
                trial_x += step_m
            elif key == ord("w"):
                trial_y += step_m
            elif key == ord("s"):
                trial_y = max(0.0, trial_y - step_m)
            elif key == ord("j"):
                trial_x = max(0.0, trial_x - (5.0 * step_m))
            elif key == ord("l"):
                trial_x += 5.0 * step_m
            elif key == ord("i"):
                trial_y += 5.0 * step_m
            elif key == ord("k"):
                trial_y = max(0.0, trial_y - (5.0 * step_m))
            elif key == ord("r"):
                trial_x = original_x
                trial_y = original_y
            elif key == ord("p"):
                print(
                    "Suggested TWIN_CONFIG update | "
                    f"workspace_active_inset_x_m={trial_x:.6f} | "
                    f"workspace_active_inset_y_m={trial_y:.6f}"
                )
            elif key == ord("o"):
                out_path = (
                    Path(overlay_path).expanduser().resolve()
                    if overlay_path is not None
                    else Path(base_config["outputs"]["calibration_overlay_image"]).expanduser().resolve()
                )
                _save_image(out_path, disp)
                print(f"Saved calibration overlay: {out_path}")
        print(
            "Final TWIN_CONFIG values | "
            f"workspace_active_inset_x_m={trial_x:.6f} | "
            f"workspace_active_inset_y_m={trial_y:.6f}"
        )
    finally:
        cv2.destroyWindow(win)


def _action_dim(libero_env) -> int:
    direct = getattr(libero_env, "action_dim", None)
    if direct is not None:
        return int(direct)
    inner = getattr(libero_env, "_env", None)
    if inner is not None:
        inner_dim = getattr(inner, "action_dim", None)
        if inner_dim is not None:
            return int(inner_dim)
    action_space = getattr(libero_env, "action_space", None)
    shape = getattr(action_space, "shape", None)
    if shape and len(shape) > 0:
        return int(shape[0])
    raise RuntimeError("Could not infer LIBERO action dimension.")


def _run_preview_loop(config: Mapping[str, Any]) -> None:
    detector = TabletopTwinDetector(config)
    camera_cfg = dict(config["camera"])
    use_async_camera = parse_bool(camera_cfg.get("async_latest_frame", True))
    latest_camera: LatestFrameCamera | None = None
    cap: cv2.VideoCapture | None = None
    if use_async_camera:
        latest_camera = LatestFrameCamera(camera_cfg).start()
    else:
        cap = _open_camera_from_config(camera_cfg)
    previous_xy: dict[str, np.ndarray] = {}
    previous_runtime: DetectionRuntime | None = None
    win = "aruco_digital_twin_preview"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        warmup = max(1, int(camera_cfg.get("warmup_frames", 1)))
        frame_timeout = max(0.1, float(camera_cfg.get("latest_frame_timeout_sec", 3.0)))
        if latest_camera is not None:
            latest_camera.wait_for_warmup(warmup, timeout_sec=max(frame_timeout, warmup * 0.2))
        else:
            assert cap is not None
            for _ in range(warmup):
                _read_camera_frame(cap, camera_cfg)
        while True:
            if latest_camera is not None:
                camera_frame = latest_camera.read_latest(timeout_sec=frame_timeout)
                frame = camera_frame.frame_bgr
                frame_age_ms = max(0.0, (time.monotonic() - camera_frame.captured_monotonic) * 1000.0)
            else:
                assert cap is not None
                frame = _read_camera_frame(cap, camera_cfg)
                frame_age_ms = 0.0
            try:
                result = detector.detect_layout(frame, previous_xy=previous_xy, previous_runtime=previous_runtime)
                previous_xy = {
                    **{k: np.asarray(v, dtype=np.float64) for k, v in result.runtime.bin_centers_board.items()},
                    **{k: np.asarray(v, dtype=np.float64) for k, v in result.runtime.cube_centers_board.items()},
                }
                previous_runtime = result.runtime
                disp = result.overlay_bgr
            except Exception as exc:
                disp = frame.copy()
                cv2.putText(disp, str(exc), (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(
                disp,
                f"frame_age={frame_age_ms:.0f}ms",
                (20, max(30, disp.shape[0] - 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (40, 220, 40) if frame_age_ms < 150.0 else (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        if latest_camera is not None:
            latest_camera.close()
        if cap is not None:
            cap.release()
        cv2.destroyWindow(win)


def _run_sync_loop(
    config: Mapping[str, Any],
    sync_log_jsonl: str | Path,
    duration_sec: float,
    hz: float,
    preview: bool,
) -> None:
    from lerobot.envs.factory import make_env, make_env_config
    from lerobot.envs.utils import close_envs

    detector = TabletopTwinDetector(config)
    camera_cfg = dict(config["camera"])
    use_async_camera = parse_bool(camera_cfg.get("async_latest_frame", True))
    latest_camera: LatestFrameCamera | None = None
    cap: cv2.VideoCapture | None = None
    if use_async_camera:
        latest_camera = LatestFrameCamera(camera_cfg).start()
        logging.info("Camera low-latency latest-frame reader enabled.")
    else:
        cap = _open_camera_from_config(camera_cfg)
        logging.info("Camera synchronous reader enabled.")
    task_id = int(config["libero"]["task_id"])
    env_cfg = make_env_config(
        "libero",
        task=str(config["libero"]["suite"]),
        task_ids=[task_id],
        camera_name="agentview_image,robot0_eye_in_hand_image",
        observation_width=256,
        observation_height=256,
        obs_type="pixels_agent_pos",
        robot="UR5e",
        init_states=False,
        control_mode="relative",
    )
    envs = None
    vec_env = None
    previous_xy: dict[str, np.ndarray] = {}
    previous_runtime: DetectionRuntime | None = None
    win = "aruco_digital_twin_sync" if preview else None
    if preview:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        envs = make_env(env_cfg, n_envs=1, use_async_envs=False, trust_remote_code=False)
        suite_name = str(config["libero"]["suite"])
        vec_env = envs[suite_name][task_id]
        _obs, _ = vec_env.reset(seed=int(config["libero"]["seed"]))
        libero_env = vec_env.envs[0]
        action_dim = _action_dim(libero_env)
        warmup = max(1, int(camera_cfg.get("warmup_frames", 1)))
        frame_timeout = max(0.1, float(camera_cfg.get("latest_frame_timeout_sec", 3.0)))
        if latest_camera is not None:
            latest_camera.wait_for_warmup(warmup, timeout_sec=max(frame_timeout, warmup * 0.2))
        else:
            assert cap is not None
            for _ in range(warmup):
                _read_camera_frame(cap, camera_cfg)
        t_start = time.time()
        period = 1.0 / max(0.5, float(hz))
        step_idx = 0
        last_error_text: str | None = None
        last_overlay_bgr: np.ndarray | None = None
        last_frame_age_ms: float | None = None
        last_loop_ms: float | None = None
        while True:
            if duration_sec > 0 and (time.time() - t_start) >= duration_sec:
                break
            if latest_camera is not None:
                camera_frame = latest_camera.read_latest(timeout_sec=frame_timeout)
                frame = camera_frame.frame_bgr
                last_frame_age_ms = max(0.0, (time.monotonic() - camera_frame.captured_monotonic) * 1000.0)
            else:
                assert cap is not None
                frame = _read_camera_frame(cap, camera_cfg)
                last_frame_age_ms = 0.0
            t0 = time.monotonic()
            try:
                result = detector.detect_layout(frame, previous_xy=previous_xy, previous_runtime=previous_runtime)
                previous_xy = {
                    **{k: np.asarray(v, dtype=np.float64) for k, v in result.runtime.bin_centers_board.items()},
                    **{k: np.asarray(v, dtype=np.float64) for k, v in result.runtime.cube_centers_board.items()},
                }
                previous_runtime = result.runtime
                apply_layout_snapshot_to_libero_env(libero_env, result.layout_snapshot)
                action = np.zeros((1, action_dim), dtype=np.float32)
                action[0, -1] = -1.0
                _obs, _, _, _, _ = vec_env.step(action)
                step_idx += 1
                _append_jsonl(
                    sync_log_jsonl,
                    {
                        "timestamp_utc": _now_utc_iso(),
                        "step": int(step_idx),
                        "layout_snapshot": result.layout_snapshot,
                    },
                )
                last_error_text = None
                last_overlay_bgr = result.overlay_bgr.copy()
            except Exception as exc:
                last_error_text = str(exc)
                logging.warning("Digital twin frame skipped: %s", exc)
                action = np.zeros((1, action_dim), dtype=np.float32)
                action[0, -1] = -1.0
                _obs, _, _, _, _ = vec_env.step(action)
            last_loop_ms = (time.monotonic() - t0) * 1000.0
            if preview and win is not None:
                disp = frame.copy() if last_overlay_bgr is None else last_overlay_bgr.copy()
                cv2.putText(
                    disp,
                    f"frame_age={last_frame_age_ms:.0f}ms loop={last_loop_ms:.0f}ms",
                    (20, max(30, disp.shape[0] - 24)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (40, 220, 40) if (last_frame_age_ms or 0.0) < 150.0 else (0, 180, 255),
                    2,
                    cv2.LINE_AA,
                )
                if last_error_text:
                    cv2.putText(
                        disp,
                        last_error_text,
                        (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                cv2.imshow(win, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            dt = time.monotonic() - t0
            if dt < period:
                time.sleep(period - dt)
    finally:
        if latest_camera is not None:
            latest_camera.close()
        if cap is not None:
            cap.release()
        if preview and win is not None:
            cv2.destroyWindow(win)
        if envs is not None:
            close_envs(envs)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ArUCo-driven real-to-LIBERO tabletop digital twin.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("print-setup", help="Print the exact marker placement derived from the in-code twin settings.")

    sub.add_parser("preview", help="Preview live ArUCo/bin/cube detection without starting LIBERO.")

    ap_snapshot = sub.add_parser("snapshot", help="Capture one real-world layout snapshot and save it as JSON.")
    ap_snapshot.add_argument("--output", default=None)
    ap_snapshot.add_argument("--preview", default="false")

    ap_cal = sub.add_parser(
        "calibrate-insets",
        help="Freeze one live frame and interactively tune workspace_active_inset_x_m / workspace_active_inset_y_m.",
    )
    ap_cal.add_argument("--step-mm", type=float, default=2.0)
    ap_cal.add_argument("--overlay-output", default=None)

    ap_sync = sub.add_parser("sync", help="Continuously update LIBERO object positions from the real table.")
    ap_sync.add_argument("--sync-log-jsonl", default=None)
    ap_sync.add_argument("--duration-sec", type=float, default=0.0)
    ap_sync.add_argument("--hz", type=float, default=10.0)
    ap_sync.add_argument("--preview", default="true")
    ap_sync.add_argument(
        "--async-camera",
        default=None,
        help="Override camera.async_latest_frame for sync mode (true/false). Default uses TWIN_CONFIG.",
    )
    ap_sync.add_argument("--camera-backend", default=None, help="Override camera backend, e.g. ffmpeg or v4l2.")
    ap_sync.add_argument("--frame-timeout-sec", type=float, default=None)

    return ap


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", force=True)

    config = load_twin_config(None)

    if args.cmd == "print-setup":
        print(_print_setup(config))
        return

    if args.cmd == "preview":
        _run_preview_loop(config)
        return

    if args.cmd == "snapshot":
        result = _capture_best_detection_from_config(config)
        out_path = args.output or config["outputs"]["layout_snapshot_json"]
        out = _save_layout_snapshot(out_path, result.layout_snapshot)
        logging.info("Saved layout snapshot: %s", out)
        if parse_bool(args.preview):
            win = "aruco_snapshot"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.imshow(win, result.overlay_bgr)
            cv2.waitKey(0)
            cv2.destroyWindow(win)
        return

    if args.cmd == "calibrate-insets":
        _run_calibrate_insets_loop(
            config,
            step_mm=float(args.step_mm),
            overlay_path=args.overlay_output,
        )
        return

    if args.cmd == "sync":
        if args.async_camera is not None:
            config["camera"]["async_latest_frame"] = parse_bool(args.async_camera)
        if args.camera_backend is not None:
            config["camera"]["backend"] = str(args.camera_backend)
        if args.frame_timeout_sec is not None:
            config["camera"]["latest_frame_timeout_sec"] = float(args.frame_timeout_sec)
        log_path = args.sync_log_jsonl or config["outputs"]["sync_log_jsonl"]
        _run_sync_loop(
            config=config,
            sync_log_jsonl=log_path,
            duration_sec=float(args.duration_sec),
            hz=float(args.hz),
            preview=parse_bool(args.preview),
        )
        return

    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
