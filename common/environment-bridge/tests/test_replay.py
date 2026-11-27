from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rl_bridge import render_replay
from rl_bridge.replay import _grid, _layout, _output_paths, _with_final_hold, _with_initial_hold


class ReplayTests(unittest.TestCase):
    def test_initial_hold_preserves_original_replay(self) -> None:
        replay = {"physics_fps": 60, "frames": [{"tick": 0}, {"tick": 1}]}
        padded = _with_initial_hold(replay, 2.0)
        self.assertEqual(len(padded["frames"]), 122)
        self.assertEqual(padded["frames"][:120], [{"tick": 0}] * 120)
        self.assertEqual(padded["frames"][120:], replay["frames"])
        self.assertEqual(len(replay["frames"]), 2)
        self.assertEqual(_with_initial_hold(replay, 0), replay)
        self.assertEqual(_with_initial_hold({"frames": []}, 2), {"frames": []})

    def test_initial_hold_rejects_invalid_durations(self) -> None:
        for seconds in (-1, 31, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _with_initial_hold({}, seconds)

    def test_replay_format_writes_captured_data_without_rendering(self) -> None:
        replay = {
            "version": 1,
            "physics_fps": 60,
            "bodies": ["Body"],
            "frames": [{"tick": 0, "transforms": [[0, 1, 2, 0, 0, 0, 1]]}],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "episode.replay.json"
            result = render_replay(
                replay,
                {"format": "replay", "path": str(output)},
                godot_executable="unused",
                project_path="unused",
            )
            self.assertEqual(result, output.resolve())
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), replay)

    def test_recording_requires_an_output_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "output path"):
            render_replay(
                {},
                {"format": "replay"},
                godot_executable="unused",
                project_path="unused",
            )

    def test_final_hold_repeats_the_last_frame(self) -> None:
        replay = {"physics_fps": 60, "frames": [{"tick": 0}, {"tick": 1}]}
        padded = _with_final_hold(replay, 1.0)
        self.assertEqual(padded["frames"][:2], replay["frames"])
        self.assertEqual(padded["frames"][2:], [{"tick": 1}] * 60)
        self.assertEqual(_with_final_hold({"frames": []}, 1), {"frames": []})
        with self.assertRaises(ValueError):
            _with_final_hold(replay, 31)

    def test_layout_defaults_and_validation(self) -> None:
        self.assertEqual(_layout({}), ("single", [""]))
        self.assertEqual(_layout({"camera": "front"}), ("single", ["front"]))
        self.assertEqual(_layout({"cameras": ["front", "side"]}), ("grid", ["front", "side"]))
        self.assertEqual(_layout({"layout": "director"})[0], "director")
        for bad in (
            {"layout": "mosaic"},
            {"layout": "single", "cameras": ["front", "side"]},
            {"layout": "picture_in_picture", "cameras": ["front"]},
        ):
            with self.assertRaises(ValueError):
                _layout(bad)

    def test_grid_keeps_every_tile_at_the_output_aspect(self) -> None:
        self.assertEqual(_grid(1, 1280, 720), (1280, 720, "0_0"))
        self.assertEqual(_grid(2, 1280, 720), (640, 360, "0_0|640_0"))
        self.assertEqual(_grid(3, 1280, 720), (640, 360, "0_0|640_0|0_360"))
        self.assertEqual(_grid(4, 1280, 720), (640, 360, "0_0|640_0|0_360|640_360"))
        self.assertEqual(_grid(5, 1280, 720)[:2], (426, 240))  # 3x3, sizes kept even

    def test_separate_layout_writes_one_file_per_camera(self) -> None:
        output = Path("runs/episode.mp4")
        self.assertEqual(_output_paths(output, "grid", ["front", "side"]), [output])
        self.assertEqual(
            _output_paths(output, "separate", ["front", "side"]),
            [Path("runs/episode-front.mp4"), Path("runs/episode-side.mp4")],
        )


if __name__ == "__main__":
    unittest.main()
