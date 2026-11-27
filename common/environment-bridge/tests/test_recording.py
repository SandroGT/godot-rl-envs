from __future__ import annotations

import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rl_bridge import GodotEnv


def unstarted_env(request: dict | None) -> GodotEnv:
    """A GodotEnv with its recording state but no Godot process."""
    env = object.__new__(GodotEnv)
    env._recording_request = request
    env._recording_executor = None
    env._recording_jobs = {}
    env._recording_paths = {}
    env.godot_executable = Path("godot")
    env.project_path = Path("project")
    return env


class RecordingTests(unittest.TestCase):
    def test_the_last_step_queues_the_video_without_waiting_for_it(self) -> None:
        started, may_finish = threading.Event(), threading.Event()
        with TemporaryDirectory() as folder:
            output = Path(folder) / "episode.mp4"

            def slow_render(*_args: object, **_kwargs: object) -> Path:
                started.set()
                may_finish.wait(timeout=2.0)
                return output.resolve()

            env = unstarted_env({"format": "mp4", "path": str(output)})
            info = {"replay": {"frames": []}, "recording_request": {"format": "mp4", "path": str(output)}}
            with patch("rl_bridge.env.render_replay", side_effect=slow_render):
                env._queue_recording(info)
                self.assertNotIn("replay", info)
                self.assertEqual(info["recording"]["status"], "queued")
                self.assertTrue(started.wait(timeout=1.0))
                self.assertEqual(env.recording_status(0)["status"], "rendering")
                may_finish.set()
                done = env.wait_for_recording(0, timeout=1.0)
            self.assertEqual(done, {"id": 0, "status": "ready", "path": str(output.resolve())})
            self.assertEqual(env.recording_status(0)["status"], "ready")
            self.assertEqual(env.wait_for_recordings(), [done])
            assert env._recording_executor is not None
            env._recording_executor.shutdown()

    def test_nothing_is_queued_without_a_request_or_a_replay(self) -> None:
        env = unstarted_env(None)
        info = {"replay": {"frames": []}}
        env._queue_recording(info)
        self.assertNotIn("recording", info)
        env = unstarted_env({"path": "episode.mp4"})
        info = {}
        env._queue_recording(info)
        self.assertNotIn("recording", info)
        with self.assertRaises(KeyError):
            env.recording_status(0)

    def test_a_failed_render_is_reported(self) -> None:
        env = unstarted_env({"format": "mp4", "path": "episode.mp4"})
        with patch("rl_bridge.env.render_replay", side_effect=RuntimeError("no renderer")):
            env._queue_recording({"replay": {"frames": []}})
            assert env._recording_executor is not None
            env._recording_executor.shutdown(wait=True)
        status = env.recording_status(0)
        self.assertEqual(status["status"], "failed")
        self.assertIn("no renderer", status["error"])


if __name__ == "__main__":
    unittest.main()
