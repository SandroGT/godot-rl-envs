from __future__ import annotations

import socket
import subprocess
import sys
import threading
import unittest
from pathlib import Path

from rl_bridge import EpisodeFinished, GodotEnv, NotReset
from rl_bridge.transport import FramedJSONConnection


class FakeGodotProcess:
    def __init__(self, command: list[str], **_kwargs: object) -> None:
        port_argument = next(value for value in command if value.startswith("--rl-port="))
        self._port = int(port_argument.split("=", 1)[1])
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def wait(self, timeout: float | None = None) -> int:
        self._thread.join(timeout)
        if self._thread.is_alive():
            assert timeout is not None
            raise subprocess.TimeoutExpired("fake-godot", timeout)
        return 0

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass

    def poll(self) -> int | None:
        return None if self._thread.is_alive() else 0

    def _serve(self) -> None:
        sock = socket.create_connection(("127.0.0.1", self._port), timeout=2.0)
        connection = FramedJSONConnection(sock)
        connection.send(
            {
                "type": "hello",
                "protocol_version": 0,
                "env": "test-env",
                "env_version": "test",
                "description": {
                    "action_space": {"kind": "discrete", "n": 2},
                    "observation_size": 1,
                },
            }
        )
        reset = connection.receive()
        connection.send(
            {
                "type": "reset_result",
                "id": reset["id"],
                "obs": [0.0],
                "info": {"events": [{"type": "episode_started"}]},
            }
        )
        step = connection.receive()
        connection.send(
            {
                "type": "step_result",
                "id": step["id"],
                "obs": [1.0],
                "reward": 0.0,
                "terminated": True,
                "truncated": False,
                "info": {"events": [{"type": "episode_ended"}]},
            }
        )
        close = connection.receive()
        connection.send({"type": "ok", "id": close["id"]})
        connection.close()


class GodotEnvLifecycleTests(unittest.TestCase):
    def test_reset_step_finished_error_and_close(self) -> None:
        env = GodotEnv(
            env_name="test-env",
            project_path=Path.cwd(),
            godot_path=sys.executable,
            process_factory=FakeGodotProcess,
        )
        with self.assertRaises(NotReset):
            env.step(0)
        observation, info = env.reset(seed=4)
        self.assertEqual(observation, [0.0])
        self.assertEqual(info["events"][0]["type"], "episode_started")
        observation, reward, terminated, truncated, info = env.step(1)
        self.assertEqual(observation, [1.0])
        self.assertEqual(reward, 0.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["events"][0]["type"], "episode_ended")
        with self.assertRaises(EpisodeFinished):
            env.step(0)
        env.close()


if __name__ == "__main__":
    unittest.main()
