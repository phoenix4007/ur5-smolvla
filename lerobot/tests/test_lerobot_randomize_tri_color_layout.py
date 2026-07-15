from __future__ import annotations

import unittest

import numpy as np

from lerobot.scripts.lerobot_randomize_tri_color_layout import XYBounds, sample_uniform_layout


BIN_NAMES = ("sorting_bin_red_1", "sorting_bin_green_1", "sorting_bin_blue_1")
CUBE_NAMES = ("sorting_cube_red_1", "sorting_cube_green_1", "sorting_cube_blue_1")
BIN_BOUNDS = XYBounds(-0.3050, 0.0850, -0.2350, 0.1150)
CUBE_BOUNDS = XYBounds(-0.3515, 0.1315, -0.2815, 0.1615)


def _sample(seed: int):
    return sample_uniform_layout(
        rng=np.random.default_rng(seed),
        bin_names=BIN_NAMES,
        cube_names=CUBE_NAMES,
        bin_bounds=BIN_BOUNDS,
        cube_bounds=CUBE_BOUNDS,
        min_bin_distance=0.18,
        min_cube_distance=0.095,
        min_cube_bin_distance=0.12,
        max_candidates=5000,
    )


class UniformLayoutRandomizationTest(unittest.TestCase):
    def test_reproducible_and_respects_constraints(self) -> None:
        first = _sample(1234)
        second = _sample(1234)
        for name in BIN_NAMES:
            np.testing.assert_array_equal(first.bins[name], second.bins[name])
        for name in CUBE_NAMES:
            np.testing.assert_array_equal(first.cubes[name], second.cubes[name])

        bins = np.stack([first.bins[name] for name in BIN_NAMES])
        cubes = np.stack([first.cubes[name] for name in CUBE_NAMES])
        self.assertGreaterEqual(
            min(np.linalg.norm(bins[i] - bins[j]) for i in range(3) for j in range(i + 1, 3)),
            0.18,
        )
        self.assertGreaterEqual(
            min(np.linalg.norm(cubes[i] - cubes[j]) for i in range(3) for j in range(i + 1, 3)),
            0.095,
        )
        self.assertGreaterEqual(
            float(np.min(np.linalg.norm(cubes[:, None, :] - bins[None, :, :], axis=-1))),
            0.12,
        )

    def test_does_not_collapse_to_corners_or_zones(self) -> None:
        source_points = np.stack([_sample(seed).cubes["sorting_cube_red_1"] for seed in range(360)])
        x_edges = np.linspace(CUBE_BOUNDS.x_min, CUBE_BOUNDS.x_max, 4)
        y_edges = np.linspace(CUBE_BOUNDS.y_min, CUBE_BOUNDS.y_max, 4)
        occupied = np.zeros((3, 3), dtype=np.int64)
        for x, y in source_points:
            xi = min(2, int(np.searchsorted(x_edges[1:-1], x, side="right")))
            yi = min(2, int(np.searchsorted(y_edges[1:-1], y, side="right")))
            occupied[xi, yi] += 1

        self.assertTrue(np.all(occupied > 0), occupied)

        x_span = CUBE_BOUNDS.x_max - CUBE_BOUNDS.x_min
        y_span = CUBE_BOUNDS.y_max - CUBE_BOUNDS.y_min
        near_x_edge = (
            np.minimum(source_points[:, 0] - CUBE_BOUNDS.x_min, CUBE_BOUNDS.x_max - source_points[:, 0])
            < 0.08 * x_span
        )
        near_y_edge = (
            np.minimum(source_points[:, 1] - CUBE_BOUNDS.y_min, CUBE_BOUNDS.y_max - source_points[:, 1])
            < 0.08 * y_span
        )
        corner_fraction = float(np.mean(near_x_edge & near_y_edge))
        self.assertLess(corner_fraction, 0.20)


if __name__ == "__main__":
    unittest.main()
