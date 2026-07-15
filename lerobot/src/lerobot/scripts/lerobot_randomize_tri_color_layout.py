"""Sample continuous randomized layouts for tri-color cube sorting.

Candidates are drawn independently from uniform distributions over the legal
center bounds. The complete candidate layout is rejected when any geometric
constraint fails. This avoids the positional bias introduced by sequentially
placing objects into named zones or edge/corner scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class XYBounds:
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def validate(self, label: str) -> None:
        if not self.x_min < self.x_max:
            raise ValueError(f"{label} x bounds must satisfy x_min < x_max.")
        if not self.y_min < self.y_max:
            raise ValueError(f"{label} y bounds must satisfy y_min < y_max.")

    @property
    def low(self) -> np.ndarray:
        return np.asarray([self.x_min, self.y_min], dtype=np.float64)

    @property
    def high(self) -> np.ndarray:
        return np.asarray([self.x_max, self.y_max], dtype=np.float64)


@dataclass(frozen=True)
class UniformLayoutSample:
    bins: dict[str, np.ndarray]
    cubes: dict[str, np.ndarray]
    candidate_attempts: int


def _pairwise_clear(points: np.ndarray, minimum_distance: float) -> bool:
    if points.shape[0] < 2:
        return True
    delta = points[:, None, :] - points[None, :, :]
    distances_sq = np.sum(delta * delta, axis=-1)
    upper = np.triu_indices(points.shape[0], k=1)
    return bool(np.all(distances_sq[upper] >= float(minimum_distance) ** 2))


def sample_uniform_layout(
    *,
    rng: np.random.Generator,
    bin_names: Sequence[str],
    cube_names: Sequence[str],
    bin_bounds: XYBounds,
    cube_bounds: XYBounds,
    min_bin_distance: float,
    min_cube_distance: float,
    min_cube_bin_distance: float,
    max_candidates: int = 5000,
) -> UniformLayoutSample:
    """Sample uniformly from the geometrically valid joint layout space.

    Every candidate draws every object independently over its complete legal
    rectangle. Rejecting the complete candidate conditions that product-uniform
    distribution only on collision/clearance constraints; no grid, scenario,
    mirror, source-zone, edge, or corner preference is involved.
    """

    ordered_bins = tuple(sorted(str(name) for name in bin_names))
    ordered_cubes = tuple(sorted(str(name) for name in cube_names))
    if not ordered_bins:
        raise ValueError("At least one bin name is required.")
    if not ordered_cubes:
        raise ValueError("At least one cube name is required.")
    bin_bounds.validate("bin")
    cube_bounds.validate("cube")
    if min(min_bin_distance, min_cube_distance, min_cube_bin_distance) < 0.0:
        raise ValueError("Minimum distances must be non-negative.")
    if int(max_candidates) <= 0:
        raise ValueError("max_candidates must be positive.")

    for candidate_idx in range(1, int(max_candidates) + 1):
        bin_xy = rng.uniform(bin_bounds.low, bin_bounds.high, size=(len(ordered_bins), 2))
        cube_xy = rng.uniform(cube_bounds.low, cube_bounds.high, size=(len(ordered_cubes), 2))

        if not _pairwise_clear(bin_xy, min_bin_distance):
            continue
        if not _pairwise_clear(cube_xy, min_cube_distance):
            continue

        cube_bin_delta = cube_xy[:, None, :] - bin_xy[None, :, :]
        cube_bin_distances_sq = np.sum(cube_bin_delta * cube_bin_delta, axis=-1)
        if np.any(cube_bin_distances_sq < float(min_cube_bin_distance) ** 2):
            continue

        return UniformLayoutSample(
            bins={name: bin_xy[idx].copy() for idx, name in enumerate(ordered_bins)},
            cubes={name: cube_xy[idx].copy() for idx, name in enumerate(ordered_cubes)},
            candidate_attempts=candidate_idx,
        )

    raise RuntimeError(
        "Failed to sample a valid continuous-uniform layout after "
        f"{int(max_candidates)} complete candidates. Relax spacing constraints or enlarge the workspace."
    )
