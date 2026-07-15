#!/usr/bin/env python3
"""Audit recorded tri-color layouts against the constrained-uniform sampler."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.scripts.lerobot_randomize_tri_color_layout import XYBounds, sample_uniform_layout


def _load_saved_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("saved_to_dataset"):
            rows.append(row)
    if not rows:
        raise RuntimeError(f"No saved dataset rows found in {path}.")
    return rows


def _points(snapshot: dict[str, Any], key: str) -> dict[str, np.ndarray]:
    return {
        str(name): np.asarray(xy, dtype=np.float64).reshape(2)
        for name, xy in dict(snapshot[key]).items()
    }


def _zone_counts(points: np.ndarray, bounds: XYBounds) -> np.ndarray:
    x_edges = np.linspace(bounds.x_min, bounds.x_max, 4)
    y_edges = np.linspace(bounds.y_min, bounds.y_max, 4)
    counts = np.zeros((3, 3), dtype=np.int64)
    for x, y in points:
        xi = min(2, int(np.searchsorted(x_edges[1:-1], x, side="right")))
        yi = min(2, int(np.searchsorted(y_edges[1:-1], y, side="right")))
        counts[xi, yi] += 1
    return counts


def _corner_fraction(points: np.ndarray, bounds: XYBounds, edge_fraction: float = 0.08) -> float:
    x_margin = edge_fraction * (bounds.x_max - bounds.x_min)
    y_margin = edge_fraction * (bounds.y_max - bounds.y_min)
    near_x = np.minimum(points[:, 0] - bounds.x_min, bounds.x_max - points[:, 0]) < x_margin
    near_y = np.minimum(points[:, 1] - bounds.y_min, bounds.y_max - points[:, 1]) < y_margin
    return float(np.mean(near_x & near_y))


def _ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, dtype=np.float64))
    b = np.sort(np.asarray(b, dtype=np.float64))
    values = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, values, side="right") / len(a)
    cdf_b = np.searchsorted(b, values, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _ks_asymptotic_pvalue(d_stat: float, n_a: int, n_b: int) -> float:
    effective_n = math.sqrt((n_a * n_b) / (n_a + n_b))
    if effective_n <= 0.0:
        return 0.0
    lam = (effective_n + 0.12 + 0.11 / effective_n) * float(d_stat)
    value = 0.0
    for k in range(1, 101):
        term = 2.0 * ((-1.0) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
        value += term
        if abs(term) < 1e-12:
            break
    return float(np.clip(value, 0.0, 1.0))


def _lag_one_correlation(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 3 or np.std(values[:-1]) < 1e-12 or np.std(values[1:]) < 1e-12:
        return None
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


def _minimum_pair_distance(points: dict[str, np.ndarray]) -> float:
    values = list(points.values())
    if len(values) < 2:
        return float("inf")
    return min(float(np.linalg.norm(values[i] - values[j])) for i in range(len(values)) for j in range(i + 1, len(values)))


def _bounds_violation_count(points: np.ndarray, bounds: XYBounds, tolerance: float = 1e-5) -> int:
    invalid = (
        (points[:, 0] < bounds.x_min - tolerance)
        | (points[:, 0] > bounds.x_max + tolerance)
        | (points[:, 1] < bounds.y_min - tolerance)
        | (points[:, 1] > bounds.y_max + tolerance)
    )
    return int(np.sum(invalid))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--reference-layouts", type=int, default=2000)
    parser.add_argument("--reference-seed", type=int, default=8675309)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    rows = _load_saved_rows(args.attempts)
    first_meta = rows[0]["layout_meta"]
    bounds_meta = first_meta["workspace_center_bounds"]
    cube_bounds = XYBounds(**{key: float(value) for key, value in bounds_meta["cube"].items()})
    bin_bounds = XYBounds(**{key: float(value) for key, value in bounds_meta["bin"].items()})

    layouts = []
    for row in rows:
        snapshot = row["layout_meta"]["layout_snapshot"]
        layouts.append((_points(snapshot, "bins_xy"), _points(snapshot, "cubes_xy")))

    bin_names = tuple(sorted(layouts[0][0]))
    cube_names = tuple(sorted(layouts[0][1]))
    all_bins = np.concatenate([np.stack([bins[name] for name in bin_names]) for bins, _ in layouts])
    all_cubes = np.concatenate([np.stack([cubes[name] for name in cube_names]) for _, cubes in layouts])
    source_points = np.stack(
        [cubes[str(row["layout_meta"]["source_cube"])] for row, (_, cubes) in zip(rows, layouts, strict=True)]
    )

    reference_rng = np.random.default_rng(args.reference_seed)
    reference_bins = []
    reference_cubes = []
    reference_candidate_attempts = []
    for _ in range(int(args.reference_layouts)):
        sample = sample_uniform_layout(
            rng=reference_rng,
            bin_names=bin_names,
            cube_names=cube_names,
            bin_bounds=bin_bounds,
            cube_bounds=cube_bounds,
            min_bin_distance=0.18,
            min_cube_distance=0.095,
            min_cube_bin_distance=0.12,
            max_candidates=5000,
        )
        reference_bins.extend(sample.bins[name] for name in bin_names)
        reference_cubes.extend(sample.cubes[name] for name in cube_names)
        reference_candidate_attempts.append(sample.candidate_attempts)
    reference_bins_arr = np.asarray(reference_bins)
    reference_cubes_arr = np.asarray(reference_cubes)

    min_bin_distance = min(_minimum_pair_distance(bins) for bins, _ in layouts)
    min_cube_distance = min(_minimum_pair_distance(cubes) for _, cubes in layouts)
    min_cube_bin_distance = min(
        float(np.linalg.norm(cube - bin_xy))
        for bins, cubes in layouts
        for cube in cubes.values()
        for bin_xy in bins.values()
    )
    signatures = [
        tuple(np.round(np.concatenate([np.concatenate(list(bins.values())), np.concatenate(list(cubes.values()))]), 6))
        for bins, cubes in layouts
    ]

    ks = {}
    for label, actual, reference in (
        ("cube_x", all_cubes[:, 0], reference_cubes_arr[:, 0]),
        ("cube_y", all_cubes[:, 1], reference_cubes_arr[:, 1]),
        ("bin_x", all_bins[:, 0], reference_bins_arr[:, 0]),
        ("bin_y", all_bins[:, 1], reference_bins_arr[:, 1]),
    ):
        d_stat = _ks_statistic(actual, reference)
        ks[label] = {
            "d": d_stat,
            "approx_p": _ks_asymptotic_pvalue(d_stat, len(actual), len(reference)),
        }

    summary_data = json.loads(args.summary.read_text(encoding="utf-8")) if args.summary else {}
    report = {
        "episodes": len(rows),
        "tasks": dict(sorted(Counter(int(row["task_id"]) for row in rows).items())),
        "unique_seeds": len({int(row["seed"]) for row in rows}),
        "unique_layouts_1e-6": len(set(signatures)),
        "sampling_methods": dict(sorted(Counter(str(row["layout_meta"].get("sampling_method")) for row in rows).items())),
        "scenario_names": dict(sorted(Counter(str(row["layout_meta"].get("scenario_name")) for row in rows).items())),
        "bounds_violations": {
            "cubes": _bounds_violation_count(all_cubes, cube_bounds),
            "bins": _bounds_violation_count(all_bins, bin_bounds),
        },
        "minimum_distances_m": {
            "bin_bin": min_bin_distance,
            "cube_cube": min_cube_distance,
            "cube_bin": min_cube_bin_distance,
        },
        "occupancy_3x3": {
            "all_cubes": _zone_counts(all_cubes, cube_bounds).tolist(),
            "source_cubes": _zone_counts(source_points, cube_bounds).tolist(),
            "all_bins": _zone_counts(all_bins, bin_bounds).tolist(),
            "reference_all_cubes": _zone_counts(reference_cubes_arr, cube_bounds).tolist(),
            "reference_all_bins": _zone_counts(reference_bins_arr, bin_bounds).tolist(),
        },
        "corner_fraction_8pct": {
            "all_cubes": _corner_fraction(all_cubes, cube_bounds),
            "reference_cubes": _corner_fraction(reference_cubes_arr, cube_bounds),
            "all_bins": _corner_fraction(all_bins, bin_bounds),
            "reference_bins": _corner_fraction(reference_bins_arr, bin_bounds),
        },
        "coordinate_ranges": {
            "cubes_min": np.min(all_cubes, axis=0).tolist(),
            "cubes_max": np.max(all_cubes, axis=0).tolist(),
            "bins_min": np.min(all_bins, axis=0).tolist(),
            "bins_max": np.max(all_bins, axis=0).tolist(),
        },
        "lag_one_source_xy": {
            "x": _lag_one_correlation(source_points[:, 0]),
            "y": _lag_one_correlation(source_points[:, 1]),
        },
        "ks_vs_constrained_uniform_reference": ks,
        "recorded_candidate_attempts": {
            "mean": float(np.mean([row["layout_meta"].get("geometric_candidate_attempts", 0) for row in rows])),
            "max": int(max(row["layout_meta"].get("geometric_candidate_attempts", 0) for row in rows)),
        },
        "reference_candidate_attempts": {
            "mean": float(np.mean(reference_candidate_attempts)),
            "p95": float(np.percentile(reference_candidate_attempts, 95)),
            "max": int(max(reference_candidate_attempts)),
        },
        "attempted_equals_saved_distribution": (
            summary_data.get("source_zone_attempt_counts") == summary_data.get("source_zone_saved_counts")
            if summary_data
            else None
        ),
    }

    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
