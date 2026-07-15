#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import re
from typing import Dict, Iterable, List, Sequence, Tuple


Rect = Tuple[float, float, float, float]
Point = Tuple[float, float]


@dataclass(frozen=True)
class SourceCube:
    key: str
    cube_name: str
    phrase: str
    color: str


@dataclass(frozen=True)
class TargetBin:
    key: str
    bin_name: str
    phrase: str


@dataclass(frozen=True)
class Scenario:
    name: str
    display_name: str


ROOT = Path(__file__).resolve().parents[1]
BDDL_DIR = ROOT / "libero" / "libero" / "bddl_files" / "libero_ur5_cube_sorting"
TASKS_INFO = BDDL_DIR / "tasks_info.txt"
TASK_MAP_FILE = ROOT / "libero" / "libero" / "benchmark" / "libero_suite_task_map.py"

TABLE_TARGET = "main_table"

# Tuned to keep objects visible/reachable in UR5e + camera frame while
# encouraging wider tabletop coverage in static task layouts.
BIN_X_MIN, BIN_X_MAX = -0.15, 0.15
BIN_Y_MIN, BIN_Y_MAX = -0.12, 0.08
CUBE_X_MIN, CUBE_X_MAX = -0.20, 0.20
CUBE_Y_MIN, CUBE_Y_MAX = -0.24, -0.06

# Conservative center-distance constraints to avoid overlaps even with region jitter.
MIN_BIN_DIST = 0.18
MIN_CUBE_DIST = 0.10
MIN_CUBE_BIN_DIST = 0.132

RANGE_W = 0.016
RANGE_H = 0.016


SCENARIOS: Sequence[Scenario] = (
    Scenario("line_layout", "line layout"),
    Scenario("split_bins_layout", "split bins layout"),
    Scenario("same_side_bins_layout", "same side bins layout"),
    Scenario("wrong_bin_layout", "cross-bin proximity layout"),
    Scenario("stacked_layout", "paired layout"),
)

SOURCES: Sequence[SourceCube] = (
    SourceCube("front_red", "sorting_cube_red_1", "front red", "red"),
    SourceCube("rear_red", "sorting_cube_red_2", "rear red", "red"),
    SourceCube("front_green", "sorting_cube_green_1", "front green", "green"),
    SourceCube("rear_green", "sorting_cube_green_2", "rear green", "green"),
)

TARGETS: Sequence[TargetBin] = (
    TargetBin("red", "sorting_bin_red_1", "red"),
    TargetBin("green", "sorting_bin_green_1", "green"),
)

TASK_COUNT_CHOICES = (4, 8, 10, 12, 16, 24, 40)
LANGUAGE_VARIANT_COUNT = 3
SCENARIO_PRIORITY = (
    "split_bins_layout",
    "same_side_bins_layout",
    "wrong_bin_layout",
    "stacked_layout",
    "line_layout",
)
SOURCE_ORDER = ("front_red", "rear_red", "front_green", "rear_green")

# Explicit reduced-suite plans keep task naming deterministic and coverage intentional.
REDUCED_TASK_PLAN = {
    4: (
        ("split_bins_layout", "front_red", "red"),
        ("same_side_bins_layout", "rear_red", "red"),
        ("wrong_bin_layout", "front_green", "green"),
        ("line_layout", "rear_green", "green"),
    ),
    8: (
        ("split_bins_layout", "front_red", "red"),
        ("split_bins_layout", "rear_green", "green"),
        ("same_side_bins_layout", "rear_red", "red"),
        ("same_side_bins_layout", "front_green", "green"),
        ("wrong_bin_layout", "front_red", "green"),
        ("wrong_bin_layout", "rear_green", "red"),
        ("stacked_layout", "rear_red", "green"),
        ("stacked_layout", "front_green", "red"),
    ),
    10: (
        ("split_bins_layout", "front_red", "red"),
        ("split_bins_layout", "rear_green", "green"),
        ("same_side_bins_layout", "rear_red", "red"),
        ("same_side_bins_layout", "front_green", "green"),
        ("wrong_bin_layout", "front_red", "green"),
        ("wrong_bin_layout", "rear_green", "red"),
        ("stacked_layout", "rear_red", "green"),
        ("stacked_layout", "front_green", "red"),
        ("line_layout", "front_red", "red"),
        ("line_layout", "rear_green", "green"),
    ),
    12: (
        ("split_bins_layout", "front_red", "red"),
        ("split_bins_layout", "rear_red", "green"),
        ("split_bins_layout", "rear_green", "green"),
        ("same_side_bins_layout", "front_red", "green"),
        ("same_side_bins_layout", "rear_red", "red"),
        ("same_side_bins_layout", "front_green", "green"),
        ("wrong_bin_layout", "front_red", "green"),
        ("wrong_bin_layout", "rear_red", "red"),
        ("wrong_bin_layout", "rear_green", "red"),
        ("stacked_layout", "front_red", "green"),
        ("stacked_layout", "rear_red", "red"),
        ("stacked_layout", "front_green", "red"),
    ),
    16: (
        ("split_bins_layout", "front_red", "red"),
        ("split_bins_layout", "rear_red", "green"),
        ("split_bins_layout", "front_green", "red"),
        ("split_bins_layout", "rear_green", "green"),
        ("same_side_bins_layout", "front_red", "green"),
        ("same_side_bins_layout", "rear_red", "red"),
        ("same_side_bins_layout", "front_green", "green"),
        ("same_side_bins_layout", "rear_green", "red"),
        ("wrong_bin_layout", "front_red", "red"),
        ("wrong_bin_layout", "rear_red", "green"),
        ("wrong_bin_layout", "front_green", "red"),
        ("wrong_bin_layout", "rear_green", "green"),
        ("stacked_layout", "front_red", "green"),
        ("stacked_layout", "rear_red", "red"),
        ("stacked_layout", "front_green", "green"),
        ("stacked_layout", "rear_green", "red"),
    ),
}


def _dist(a: Point, b: Point) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return (dx * dx + dy * dy) ** 0.5


def _center_rect(center: Point, w: float = RANGE_W, h: float = RANGE_H) -> Rect:
    cx, cy = center
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _in_bounds(p: Point, xmin: float, xmax: float, ymin: float, ymax: float) -> bool:
    return xmin <= p[0] <= xmax and ymin <= p[1] <= ymax


def _sample_point(
    rng: random.Random,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    existing_points: Sequence[Point],
    min_dist: float,
) -> Point:
    for _ in range(800):
        p = (rng.uniform(xmin, xmax), rng.uniform(ymin, ymax))
        if all(_dist(p, q) >= min_dist for q in existing_points):
            return p
    raise RuntimeError("Failed to sample point with distance constraints")


def _sample_bins(scenario_name: str, local_idx: int, rng: random.Random) -> Dict[str, Point]:
    for _ in range(600):
        if scenario_name == "line_layout":
            y = rng.uniform(-0.03, 0.04)
            spread = rng.uniform(0.19, 0.22)
            cx = rng.uniform(-0.01, 0.01)
            red = (cx - spread / 2, y + rng.uniform(-0.008, 0.008))
            green = (cx + spread / 2, y + rng.uniform(-0.008, 0.008))

        elif scenario_name == "split_bins_layout":
            red = (-rng.uniform(0.08, 0.11), rng.uniform(-0.05, 0.05))
            green = (rng.uniform(0.08, 0.11), rng.uniform(-0.05, 0.05))
            if local_idx % 2 == 1:
                red, green = green, red

        elif scenario_name == "same_side_bins_layout":
            side = -1.0 if local_idx % 2 == 0 else 1.0
            x_far = side * rng.uniform(0.09, 0.11)
            x_near = side * rng.uniform(0.01, 0.03)
            y_top = rng.uniform(0.01, 0.05)
            y_bottom = rng.uniform(-0.14, -0.10)
            if (local_idx // 2) % 2 == 0:
                red = (x_far, y_top)
                green = (x_near, y_bottom)
            else:
                red = (x_near, y_bottom)
                green = (x_far, y_top)

        elif scenario_name == "wrong_bin_layout":
            x_mag = rng.uniform(0.08, 0.11)
            red = (-x_mag, rng.uniform(-0.02, 0.04))
            green = (x_mag, rng.uniform(-0.02, 0.04))
            if local_idx % 2 == 1:
                red, green = green, red

        elif scenario_name == "stacked_layout":
            x_mag = rng.uniform(0.08, 0.11)
            if local_idx % 2 == 0:
                red = (-x_mag, rng.uniform(0.00, 0.05))
                green = (x_mag, rng.uniform(-0.05, 0.00))
            else:
                red = (x_mag, rng.uniform(0.00, 0.05))
                green = (-x_mag, rng.uniform(-0.05, 0.00))

        else:
            raise ValueError(f"Unknown scenario: {scenario_name}")

        if not _in_bounds(red, BIN_X_MIN, BIN_X_MAX, BIN_Y_MIN, BIN_Y_MAX):
            continue
        if not _in_bounds(green, BIN_X_MIN, BIN_X_MAX, BIN_Y_MIN, BIN_Y_MAX):
            continue
        if _dist(red, green) < MIN_BIN_DIST:
            continue

        return {
            "sorting_bin_red_1": red,
            "sorting_bin_green_1": green,
        }

    raise RuntimeError(f"Failed to sample bins for scenario {scenario_name}")


def _side_mode(local_idx: int) -> str:
    return ("left", "right", "mixed")[local_idx % 3]


def _sample_cubes(
    scenario_name: str,
    local_idx: int,
    rng: random.Random,
    bins: Dict[str, Point],
) -> Dict[str, Point]:
    ref_x = 0.5 * (bins["sorting_bin_red_1"][0] + bins["sorting_bin_green_1"][0])
    if scenario_name == "split_bins_layout":
        mode = ("mixed", "left", "right", "mixed")[local_idx % 4]
    elif scenario_name == "same_side_bins_layout":
        mode = ("left", "right", "mixed")[local_idx % 3]
    elif scenario_name == "wrong_bin_layout":
        mode = ("right", "left", "mixed")[local_idx % 3]
    else:
        mode = _side_mode(local_idx)

    front_y_min, front_y_max = CUBE_Y_MIN, -0.145
    rear_y_min, rear_y_max = -0.175, CUBE_Y_MAX

    def sample_cube_xy(
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        existing_cubes: Sequence[Point],
    ) -> Point:
        for _ in range(1000):
            p = (rng.uniform(x_min, x_max), rng.uniform(y_min, y_max))
            if any(_dist(p, bp) < MIN_CUBE_BIN_DIST for bp in bins.values()):
                continue
            if any(_dist(p, cp) < MIN_CUBE_DIST for cp in existing_cubes):
                continue
            return p
        raise RuntimeError("Failed to sample cube position")

    for _ in range(1000):
        cubes: Dict[str, Point] = {}
        try:
            # Front cubes
            red_front = sample_cube_xy(CUBE_X_MIN, CUBE_X_MAX, front_y_min, front_y_max, [])
            cubes["sorting_cube_red_1"] = red_front

            green_front = sample_cube_xy(
                CUBE_X_MIN, CUBE_X_MAX, front_y_min, front_y_max, [red_front]
            )
            cubes["sorting_cube_green_1"] = green_front

            # Rear cubes
            red_rear = sample_cube_xy(
                CUBE_X_MIN,
                CUBE_X_MAX,
                rear_y_min,
                rear_y_max,
                [red_front, green_front],
            )
            cubes["sorting_cube_red_2"] = red_rear

            green_rear = sample_cube_xy(
                CUBE_X_MIN,
                CUBE_X_MAX,
                rear_y_min,
                rear_y_max,
                [red_front, green_front, red_rear],
            )
            cubes["sorting_cube_green_2"] = green_rear
        except RuntimeError:
            continue

        xs = [p[0] for p in cubes.values()]
        left_count = sum(1 for x in xs if x < ref_x - 0.03)
        right_count = sum(1 for x in xs if x > ref_x + 0.03)

        if mode == "left" and left_count < 1:
            continue
        if mode == "right" and right_count < 1:
            continue
        if mode == "mixed" and (left_count < 1 or right_count < 1):
            continue

        return cubes

    raise RuntimeError(f"Failed to sample cubes for scenario {scenario_name}, task {local_idx}")


def _nearest_bin_color(p: Point, bins: Dict[str, Point]) -> str:
    dr = _dist(p, bins["sorting_bin_red_1"])
    dg = _dist(p, bins["sorting_bin_green_1"])
    return "red" if dr <= dg else "green"


def _side_text(p: Point, bins: Dict[str, Point]) -> str:
    ref_x = 0.5 * (bins["sorting_bin_red_1"][0] + bins["sorting_bin_green_1"][0])
    if p[0] < ref_x - 0.03:
        return "on the left side of the bins"
    if p[0] > ref_x + 0.03:
        return "on the right side of the bins"
    return "between the bins"


def _source_robot_relation_text(source: SourceCube, cubes: Dict[str, Point], actor: str = "robot") -> str:
    actor = actor.strip().lower()
    if actor != "robot":
        actor = "robot"
    robot_xy: Point = (0.0, CUBE_Y_MIN - 0.08)
    source_color_names = [name for name in cubes.keys() if f"sorting_cube_{source.color}_" in name]
    if not source_color_names:
        source_color_names = list(cubes.keys())
    ranked = sorted(source_color_names, key=lambda n: float(_dist(cubes[n], robot_xy)))
    if source.cube_name == ranked[-1] and len(ranked) > 1:
        return f"farthest from the {actor}"
    return f"closest to the {actor}"


def _nearest_bin_color_for_source(source: SourceCube, cubes: Dict[str, Point], bins: Dict[str, Point]) -> str:
    source_point = cubes[source.cube_name]
    nearest_bin_name = min(
        bins.keys(),
        key=lambda b: float(_dist(source_point, bins[b])),
    )
    return "red" if nearest_bin_name == "sorting_bin_red_1" else "green"


def _source_bin_relation_text(source: SourceCube, cubes: Dict[str, Point], bins: Dict[str, Point]) -> str:
    source_point = cubes[source.cube_name]
    nearest_bin_name = min(
        bins.keys(),
        key=lambda b: float(_dist(source_point, bins[b])),
    )
    source_color_names = [name for name in cubes.keys() if f"sorting_cube_{source.color}_" in name]
    if not source_color_names:
        source_color_names = list(cubes.keys())
    ranked = sorted(
        source_color_names,
        key=lambda n: float(_dist(cubes[n], bins[nearest_bin_name])),
    )
    if source.cube_name == ranked[-1] and len(ranked) > 1:
        return f"farthest from the {('red' if nearest_bin_name == 'sorting_bin_red_1' else 'green')} bin"
    return f"closest to the {('red' if nearest_bin_name == 'sorting_bin_red_1' else 'green')} bin"


def _task_name_from_language(language: str) -> str:
    # Keep task names and language semantically identical by deriving filenames
    # directly from language text (normalized to filesystem-safe snake_case).
    cleaned = re.sub(r"[^a-z0-9]+", "_", language.lower())
    return cleaned.strip("_")


def _language_for_task(
    source: SourceCube,
    target: TargetBin,
    cubes: Dict[str, Point],
    bins: Dict[str, Point],
    variant_idx: int = 0,
) -> str:
    color = source.color
    if variant_idx == -1:
        relation_robot = "closest to the robot" if source.key.startswith("front_") else "farthest from the robot"
        return f"Pick the {color} cube {relation_robot} and place it in the {target.phrase} bin"

    relation_robot = _source_robot_relation_text(source=source, cubes=cubes, actor="robot")
    target_color = target.phrase
    nearest_bin_color = _nearest_bin_color_for_source(source=source, cubes=cubes, bins=bins)
    relation_bin = _source_bin_relation_text(source=source, cubes=cubes, bins=bins)
    variant = int(variant_idx) % LANGUAGE_VARIANT_COUNT

    if variant == 0:
        return f"Pick the {color} cube {relation_robot} and place it in the {target_color} bin"
    if variant == 1:
        return f"Pick the {color} cube {relation_bin} and place it in the {target_color} bin"
    if variant == 2:
        return (
            f"Pick the {color} cube {relation_robot} and {relation_bin} "
            f"and place it in the {target_color} bin"
        )
    raise RuntimeError(f"Unsupported language variant index: {variant}")


def _default_init_lines() -> Dict[str, str]:
    return {
        "sorting_bin_red_1": "(On sorting_bin_red_1 main_table_red_bin_init_region)",
        "sorting_bin_green_1": "(On sorting_bin_green_1 main_table_green_bin_init_region)",
        "sorting_cube_red_1": "(On sorting_cube_red_1 main_table_red_cube_front_region)",
        "sorting_cube_red_2": "(On sorting_cube_red_2 main_table_red_cube_rear_region)",
        "sorting_cube_green_1": "(On sorting_cube_green_1 main_table_green_cube_front_region)",
        "sorting_cube_green_2": "(On sorting_cube_green_2 main_table_green_cube_rear_region)",
    }


def _regions_from_layout(bins: Dict[str, Point], cubes: Dict[str, Point]) -> Dict[str, Rect]:
    return {
        "red_bin_init_region": _center_rect(bins["sorting_bin_red_1"]),
        "green_bin_init_region": _center_rect(bins["sorting_bin_green_1"]),
        "red_cube_front_region": _center_rect(cubes["sorting_cube_red_1"]),
        "red_cube_rear_region": _center_rect(cubes["sorting_cube_red_2"]),
        "green_cube_front_region": _center_rect(cubes["sorting_cube_green_1"]),
        "green_cube_rear_region": _center_rect(cubes["sorting_cube_green_2"]),
    }


def _region_block(region_name: str, rect: Rect) -> str:
    x1, y1, x2, y2 = rect
    return (
        f"      ({region_name}\n"
        f"          (:target {TABLE_TARGET})\n"
        f"          (:ranges (\n"
        f"              ({x1:.3f} {y1:.3f} {x2:.3f} {y2:.3f})\n"
        f"            )\n"
        f"          )\n"
        f"      )\n"
    )


def _layout_signature(regions: Dict[str, Rect]) -> Tuple[str, ...]:
    parts: List[str] = []
    for key in sorted(regions.keys()):
        v = regions[key]
        parts.append(f"{key}:{v[0]:.3f},{v[1]:.3f},{v[2]:.3f},{v[3]:.3f}")
    return tuple(parts)


def _build_layout_unique(
    scenario_name: str,
    local_idx: int,
    seed: int,
    used_signatures: set[Tuple[str, ...]],
) -> Tuple[Dict[str, Rect], Dict[str, Point], Dict[str, Point]]:
    for bump in range(3000):
        rng = random.Random(seed + bump)
        bins = _sample_bins(scenario_name=scenario_name, local_idx=local_idx, rng=rng)
        cubes = _sample_cubes(scenario_name=scenario_name, local_idx=local_idx, rng=rng, bins=bins)
        regions = _regions_from_layout(bins=bins, cubes=cubes)
        sig = _layout_signature(regions)
        if sig in used_signatures:
            continue
        used_signatures.add(sig)
        return regions, bins, cubes

    raise RuntimeError(f"Failed to find unique layout for scenario={scenario_name}, local_idx={local_idx}")


def build_bddl(
    language: str,
    regions: Dict[str, Rect],
    source: SourceCube,
    target: TargetBin,
) -> str:
    region_blocks = "".join(_region_block(name, rect) for name, rect in regions.items())
    contain_regions = (
        "      (contain_region\n"
        "          (:target sorting_bin_red_1)\n"
        "      )\n"
        "      (contain_region\n"
        "          (:target sorting_bin_green_1)\n"
        "      )\n"
    )

    init_lines = _default_init_lines()

    init_order = (
        "sorting_bin_red_1",
        "sorting_bin_green_1",
        "sorting_cube_red_1",
        "sorting_cube_red_2",
        "sorting_cube_green_1",
        "sorting_cube_green_2",
    )
    init_block = "\n".join(f"    {init_lines[k]}" for k in init_order)

    return f"""(define (problem LIBERO_Cube_Sorting_Manipulation)
  (:domain robosuite)
  (:language {language})
(:regions
{region_blocks}{contain_regions}    )

  (:fixtures
    main_table - table
    sorting_bin_red_1 - sorting_bin_red
    sorting_bin_green_1 - sorting_bin_green
  )

  (:objects
    sorting_cube_red_1 sorting_cube_red_2 - sorting_cube_red
    sorting_cube_green_1 sorting_cube_green_2 - sorting_cube_green
  )

  (:obj_of_interest
    {source.cube_name}
    {target.bin_name}
  )

  (:init
{init_block}
  )

  (:goal
    (And (In {source.cube_name} {target.bin_name}_contain_region))
  )

)
"""


def update_task_map(task_names: Sequence[str]) -> None:
    text = TASK_MAP_FILE.read_text(encoding="utf-8")
    marker = '    "libero_ur5_cube_sorting": ['
    start = text.find(marker)
    if start == -1:
        raise ValueError(f"Could not find suite marker in {TASK_MAP_FILE}")
    end = text.find("    ],", start)
    if end == -1:
        raise ValueError(f"Could not find suite section terminator in {TASK_MAP_FILE}")

    new_block_lines = [marker]
    for task_name in task_names:
        new_block_lines.append(f'        "{task_name}",')
    new_block_lines.append("    ],")
    new_block = "\n".join(new_block_lines)

    updated = text[:start] + new_block + text[end + len("    ],") :]
    TASK_MAP_FILE.write_text(updated, encoding="utf-8")


def iter_task_specs() -> Iterable[Tuple[str, Scenario, int, SourceCube, TargetBin, int]]:
    for scenario in SCENARIOS:
        local_idx = 0
        for source in SOURCES:
            for target in TARGETS:
                spec_name = f"{scenario.name}_{source.key}_to_{target.key}"
                yield spec_name, scenario, local_idx, source, target, local_idx % LANGUAGE_VARIANT_COUNT
                local_idx += 1


def iter_task_specs_all_variants() -> Iterable[Tuple[str, Scenario, int, SourceCube, TargetBin, int]]:
    for scenario in SCENARIOS:
        local_idx = 0
        for source in SOURCES:
            for target in TARGETS:
                for lang_variant in range(LANGUAGE_VARIANT_COUNT):
                    spec_name = f"{scenario.name}_{source.key}_to_{target.key}_v{lang_variant + 1}"
                    yield spec_name, scenario, local_idx, source, target, lang_variant
                local_idx += 1


def _select_task_specs(task_count: int) -> list[Tuple[str, Scenario, int, SourceCube, TargetBin, int]]:
    if task_count == 24:
        scenario_lookup = {s.name: s for s in SCENARIOS}
        source_lookup = {s.key: s for s in SOURCES}
        target_lookup = {t.key: t for t in TARGETS}
        per_scenario_counts: Dict[str, int] = {}
        preferred: list[Tuple[str, Scenario, int, SourceCube, TargetBin, int]] = []

        base_semantics = REDUCED_TASK_PLAN[8]
        for sem_idx, (_, source_key, target_key) in enumerate(base_semantics):
            source = source_lookup[source_key]
            target = target_lookup[target_key]
            for lang_variant in range(LANGUAGE_VARIANT_COUNT):
                scenario_name = SCENARIO_PRIORITY[(sem_idx + lang_variant) % len(SCENARIO_PRIORITY)]
                scenario = scenario_lookup[scenario_name]
                local_idx = per_scenario_counts.get(scenario_name, 0)
                per_scenario_counts[scenario_name] = local_idx + 1
                spec_name = (
                    f"{source.key}_to_{target.key}_phrase_v{lang_variant + 1}_{scenario.name}"
                )
                preferred.append((spec_name, scenario, local_idx, source, target, lang_variant))

        # Some preferred specs can still collapse to duplicate language strings after
        # geometry-conditioned phrasing. Append a deterministic fallback pool and let
        # main() pick the first `task_count` unique-language tasks.
        seen_keys: set[Tuple[str, int, str]] = set()
        out: list[Tuple[str, Scenario, int, SourceCube, TargetBin, int]] = []
        for spec_name, scenario, local_idx, source, target, lang_variant in preferred:
            key = (scenario.name, local_idx, f"{source.key}:{target.key}:{lang_variant}")
            if key in seen_keys:
                continue
            seen_keys.add(key)
            out.append((spec_name, scenario, local_idx, source, target, lang_variant))
        for spec_name, scenario, local_idx, source, target, lang_variant in iter_task_specs_all_variants():
            key = (scenario.name, local_idx, f"{source.key}:{target.key}:{lang_variant}")
            if key in seen_keys:
                continue
            seen_keys.add(key)
            out.append((spec_name, scenario, local_idx, source, target, lang_variant))
        return out

    if task_count == 40:
        return list(iter_task_specs())

    if task_count not in TASK_COUNT_CHOICES:
        raise ValueError(f"Unsupported task count {task_count}. Expected one of {TASK_COUNT_CHOICES}.")

    scenario_lookup = {s.name: s for s in SCENARIOS}
    source_lookup = {s.key: s for s in SOURCES}
    target_lookup = {t.key: t for t in TARGETS}
    if task_count not in REDUCED_TASK_PLAN:
        raise ValueError(f"No reduced task plan defined for task_count={task_count}.")

    per_scenario_counts: Dict[str, int] = {}
    selected: list[Tuple[str, Scenario, int, SourceCube, TargetBin, int]] = []

    for scenario_name, source_key, target_key in REDUCED_TASK_PLAN[task_count]:
        scenario = scenario_lookup[scenario_name]
        source = source_lookup[source_key]
        target = target_lookup[target_key]

        local_idx = per_scenario_counts.get(scenario_name, 0)
        per_scenario_counts[scenario_name] = local_idx + 1

        # For the 4/8-task suites (clean semantic subsets), use clean names without
        # layout suffixes. Larger suites keep scenario suffixes for uniqueness.
        if task_count in (4, 8):
            spec_name = f"{source.key}_to_{target.key}"
        else:
            spec_name = (
                f"{source.key}_to_{target.key}_"
                f"{scenario.name}"
            )
        # 4-task mode uses strict robot-relative language (closest/farthest from robot)
        # with no bin-relative/two-cue variants.
        lang_variant = -1 if task_count == 4 else (local_idx % LANGUAGE_VARIANT_COUNT)
        selected.append((spec_name, scenario, local_idx, source, target, lang_variant))

    if len(selected) != task_count:
        raise RuntimeError(f"Internal error: expected {task_count} selected tasks, got {len(selected)}")
    return selected


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate LIBERO UR5 cube sorting suite files.")
    ap.add_argument(
        "--task-count",
        type=int,
        choices=TASK_COUNT_CHOICES,
        default=4,
        help="Number of tasks to generate. Recommended sizes: 4, 8, 10, 12, 16, 24, 40. Default=4 (strict robot-relative subset).",
    )
    ap.add_argument("--seed-base", type=int, default=2000, help="Base seed used for deterministic layout generation.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    BDDL_DIR.mkdir(parents=True, exist_ok=True)
    for path in BDDL_DIR.glob("*.bddl"):
        path.unlink()

    selected_specs = _select_task_specs(args.task_count)
    used_signatures: set[Tuple[str, ...]] = set()
    task_names: List[str] = []
    used_task_names: set[str] = set()
    tasks_info_lines: List[str] = []

    global_idx = 0
    for spec_name, scenario, local_idx, source, target, lang_variant in selected_specs:
        if len(task_names) >= args.task_count:
            break
        del spec_name
        seed = args.seed_base + global_idx * 1301 + local_idx * 73
        regions, bins, cubes = _build_layout_unique(
            scenario_name=scenario.name,
            local_idx=local_idx,
            seed=seed,
            used_signatures=used_signatures,
        )

        language = _language_for_task(
            source=source,
            target=target,
            cubes=cubes,
            bins=bins,
            variant_idx=lang_variant,
        )
        task_name = _task_name_from_language(language)
        if task_name in used_task_names:
            global_idx += 1
            continue
        used_task_names.add(task_name)

        bddl = build_bddl(
            language=language,
            regions=regions,
            source=source,
            target=target,
        )
        (BDDL_DIR / f"{task_name}.bddl").write_text(bddl, encoding="utf-8")

        task_names.append(task_name)
        tasks_info_lines.append(f"libero/bddl_files/libero_ur5_cube_sorting/{task_name}.bddl")
        global_idx += 1

    if len(task_names) != args.task_count:
        raise RuntimeError(
            f"Could not generate requested unique tasks. requested={args.task_count} generated={len(task_names)}"
        )

    TASKS_INFO.write_text("\n".join(tasks_info_lines) + "\n", encoding="utf-8")
    update_task_map(task_names)

    print(f"[ok] generated {len(task_names)} tasks in {BDDL_DIR}")
    print(f"[ok] selected task_count={args.task_count}")
    print(f"[ok] updated tasks info: {TASKS_INFO}")
    print(f"[ok] updated suite task map: {TASK_MAP_FILE}")


if __name__ == "__main__":
    main()
