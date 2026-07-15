from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from lerobot.scripts.lerobot_eval_smolvla import (
    _build_batch_summary,
    _build_episode_schedule,
    _episode_artifact_paths,
    _ensure_evaluation_complete,
    _parse_task_ids_arg,
    _prepare_run_dir,
    _reset_episode_components,
    _resolve_task_ids,
)


class TaskScheduleTest(unittest.TestCase):
    def test_resolves_default_csv_and_all_task_ids(self) -> None:
        available = [2, 0, 1]
        default_args = SimpleNamespace(libero_task_ids=None, libero_task_id=None)
        csv_args = SimpleNamespace(libero_task_ids="2,0,2,1", libero_task_id=None)
        all_args = SimpleNamespace(libero_task_ids="all", libero_task_id=None)

        self.assertEqual(_resolve_task_ids(default_args, available), [0])
        self.assertEqual(_resolve_task_ids(csv_args, available), [2, 0, 1])
        self.assertEqual(_resolve_task_ids(all_args, available), [0, 1, 2])

    def test_rejects_invalid_task_ids(self) -> None:
        with self.assertRaises(ValueError):
            _parse_task_ids_arg("-1")
        with self.assertRaises(ValueError):
            _resolve_task_ids(
                SimpleNamespace(libero_task_ids="0,3", libero_task_id=None),
                [0, 1, 2],
            )

    def test_builds_task_major_unique_schedule(self) -> None:
        schedule = _build_episode_schedule([0, 1, 2], [1000, 1001])
        self.assertEqual(
            schedule,
            [
                (0, 1000),
                (0, 1001),
                (1, 1000),
                (1, 1001),
                (2, 1000),
                (2, 1001),
            ],
        )
        with self.assertRaises(ValueError):
            _build_episode_schedule([0, 0], [1000])


class CompactOutputTest(unittest.TestCase):
    def test_compact_run_dir_must_be_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outdir = Path(tmp) / "002000"
            self.assertEqual(_prepare_run_dir(outdir, "ignored", True), outdir)
            self.assertEqual(list(outdir.iterdir()), [])

            (outdir / "existing.txt").write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                _prepare_run_dir(outdir, "ignored", True)
            self.assertEqual((outdir / "existing.txt").read_text(encoding="utf-8"), "existing")

    def test_compact_artifacts_are_grouped_and_collision_free(self) -> None:
        run_dir = Path("/tmp/eval/002000")
        task0 = _episode_artifact_paths(
            run_dir=run_dir,
            episode_index=1,
            task_id=0,
            seed=1000,
            batch_mode=True,
            compact_output=True,
            record_video=True,
            capture_action_trace=False,
        )
        task1 = _episode_artifact_paths(
            run_dir=run_dir,
            episode_index=2,
            task_id=1,
            seed=1000,
            batch_mode=True,
            compact_output=True,
            record_video=True,
            capture_action_trace=False,
        )

        self.assertEqual(task0["jsonl_path"], run_dir / "rollouts" / "task0_seed1000.jsonl")
        self.assertEqual(task0["video_path"], run_dir / "videos" / "task0_seed1000.mp4")
        self.assertIsNone(task0["result_path"])
        self.assertIsNone(task0["action_trace_path"])
        self.assertNotEqual(task0["jsonl_path"], task1["jsonl_path"])
        self.assertNotEqual(task0["video_path"], task1["video_path"])


class EpisodeIsolationAndSummaryTest(unittest.TestCase):
    def test_resets_every_stateful_component(self) -> None:
        class Resettable:
            def __init__(self) -> None:
                self.count = 0

            def reset(self) -> None:
                self.count += 1

        components = [Resettable() for _ in range(5)]
        _reset_episode_components(*components, object())
        self.assertEqual([component.count for component in components], [1, 1, 1, 1, 1])

    def test_batch_summary_reports_per_task_and_completion(self) -> None:
        rows = [
            {"task_id": 0, "task": "red", "seed": 1000, "task_success": True},
            {"task_id": 0, "task": "red", "seed": 1001, "task_success": False},
            {"task_id": 1, "task": "green", "seed": 1000, "task_success": True},
            {"task_id": 1, "task": "green", "seed": 1001, "task_success": True},
        ]
        schedule = [(0, 1000), (0, 1001), (1, 1000), (1, 1001)]
        summary = _build_batch_summary(
            rows,
            [0, 1],
            [1000, 1001],
            expected_episodes=4,
            expected_schedule=schedule,
        )

        self.assertTrue(summary["complete"])
        self.assertEqual(summary["completed_episodes"], 4)
        self.assertEqual(summary["successes"], 3)
        self.assertEqual(summary["success_rate"], 0.75)
        self.assertEqual(summary["macro_success_rate"], 0.75)
        self.assertEqual(summary["per_task"]["0"]["success_rate"], 0.5)
        self.assertEqual(summary["per_task"]["1"]["success_rate"], 1.0)
        self.assertEqual(
            summary["successful_task_seeds"],
            [
                {"task_id": 0, "seed": 1000},
                {"task_id": 1, "seed": 1000},
                {"task_id": 1, "seed": 1001},
            ],
        )

        partial = _build_batch_summary(
            rows[:2],
            [0, 1],
            [1000, 1001],
            expected_episodes=4,
            expected_schedule=schedule,
        )
        self.assertFalse(partial["complete"])

        wrong_pairs = _build_batch_summary(
            [*rows[:3], {"task_id": 1, "task": "green", "seed": 1999, "task_success": True}],
            [0, 1],
            [1000, 1001],
            expected_episodes=4,
            expected_schedule=schedule,
        )
        self.assertFalse(wrong_pairs["complete"])

    def test_incomplete_finite_evaluation_fails(self) -> None:
        with self.assertRaises(RuntimeError):
            _ensure_evaluation_complete(
                persistent_loop=False,
                completed_schedule=[(0, 1000), (0, 1001), (1, 1000)],
                expected_schedule=[(0, 1000), (0, 1001), (1, 1000), (1, 1001)],
                interrupted=False,
            )
        with self.assertRaises(KeyboardInterrupt):
            _ensure_evaluation_complete(
                persistent_loop=False,
                completed_schedule=[(0, 1000), (0, 1001), (1, 1000)],
                expected_schedule=[(0, 1000), (0, 1001), (1, 1000), (1, 1001)],
                interrupted=True,
            )

        _ensure_evaluation_complete(
            persistent_loop=False,
            completed_schedule=[(0, 1000), (0, 1001), (1, 1000), (1, 1001)],
            expected_schedule=[(0, 1000), (0, 1001), (1, 1000), (1, 1001)],
            interrupted=False,
        )


if __name__ == "__main__":
    unittest.main()
