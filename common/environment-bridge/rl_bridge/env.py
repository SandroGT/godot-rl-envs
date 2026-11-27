from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
from typing_extensions import Self

from .errors import ERROR_TYPES, EpisodeFinished, NotReset, ProtocolError
from .replay import render_replay
from .transport import FramedJSONConnection


def _paths(result: Path | list[Path]) -> dict[str, Any]:
    """One rendered file as ``path``; the separate layout also lists every file in ``paths``."""
    if isinstance(result, list):
        return {"path": str(result[0]), "paths": [str(path) for path in result]}
    return {"path": str(result)}


class _Process(Protocol):
    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def poll(self) -> int | None: ...


class GodotEnv(gym.Env[Any, Any]):
    """Synchronous Gymnasium-style facade over one lockstep Godot process."""

    metadata = {"render_modes": [None, "human"]}

    def __init__(
        self,
        *,
        env_name: str,
        project_path: str | Path | None = None,
        build_path: str | Path | None = None,
        godot_path: str | Path | None = None,
        render_mode: str | None = None,
        timeout: float = 30.0,
        user_args: tuple[str, ...] = (),
        process_factory: Callable[..., _Process] = subprocess.Popen,
    ) -> None:
        if project_path is None and build_path is None:
            raise ValueError("Provide project_path for development or build_path for an export.")
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'.")
        self.render_mode = render_mode
        self._env_name = env_name
        self._request_id = 0
        self._has_reset = False
        self._finished = False
        self._closed = False
        self._process: _Process | None = None
        self._recording_request: dict[str, Any] | None = None
        self._recording_executor: ThreadPoolExecutor | None = None
        self._recording_jobs: dict[int, Future[Path | list[Path]]] = {}
        self._recording_paths: dict[int, str] = {}
        self._connection: FramedJSONConnection | None = None
        self.godot_executable: Path | None = None
        self.project_path = Path(project_path).resolve() if project_path is not None else None

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(timeout)
        port = listener.getsockname()[1]
        try:
            command = self._launch_command(
                project_path=project_path,
                build_path=build_path,
                godot_path=godot_path,
                port=port,
                user_args=user_args,
            )
            self.godot_executable = Path(command[0]).resolve()
            self._process = process_factory(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            client, _address = listener.accept()
            self._connection = FramedJSONConnection(client, timeout=timeout)
            hello = self._connection.receive()
            self._accept_hello(hello)
        except Exception:
            self._terminate_process()
            raise
        finally:
            listener.close()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if self._closed:
            raise ProtocolError("The environment is closed.")
        super().reset(seed=seed)
        # Gymnasium owns a persistent RNG: reset(None) must not replay seed zero.
        if seed is not None:
            actual_seed = int(seed)
        else:
            actual_seed = int(self.np_random.integers(0, 2**31))
        options = dict(options or {})
        recording = options.get("recording")
        if isinstance(recording, dict) and "format" not in recording:
            # The file's extension says what to make: a video, or the raw replay otherwise.
            suffix = Path(str(recording.get("path", ""))).suffix.lstrip(".").lower()
            video = suffix if suffix in ("mp4", "gif") else "replay"
            options["recording"] = recording = {**recording, "format": video}
        self._recording_request = recording if isinstance(recording, dict) else None
        response = self._request("reset", seed=actual_seed, options=options)
        self._expect_type(response, "reset_result")
        self._has_reset = True
        self._finished = False
        observation = self._convert_observation(response.get("obs", []))
        info = self._convert_info(response.get("info", {}))
        return observation, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if not self._has_reset:
            raise NotReset("Call reset() before step().")
        if self._finished:
            raise EpisodeFinished("Call reset() before step().")
        if isinstance(action, np.ndarray):
            action = action.tolist()
        response = self._request("step", action=action)
        self._expect_type(response, "step_result")
        reward = float(response.get("reward", 0.0))
        terminated = bool(response.get("terminated", False))
        truncated = bool(response.get("truncated", False))
        self._finished = terminated or truncated
        observation = self._convert_observation(response.get("obs", []))
        info = self._convert_info(response.get("info", {}))
        self._queue_recording(info)
        return observation, reward, terminated, truncated, info

    def _queue_recording(self, info: dict[str, Any]) -> None:
        """When a recorded episode ends, start rendering it in the background."""
        if "replay" not in info or not self._recording_request:
            return
        if self.godot_executable is None or self.project_path is None:
            raise RuntimeError("Replay rendering currently requires a local Godot project.")
        replay = info.pop("replay")
        request = dict(info.get("recording_request", self._recording_request))
        recording_id = len(self._recording_jobs)
        if self._recording_executor is None:
            self._recording_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="rl-recording"
            )
        self._recording_jobs[recording_id] = self._recording_executor.submit(
            render_replay,
            replay,
            request,
            godot_executable=self.godot_executable,
            project_path=self.project_path,
        )
        output = str(request.get("path", "")).strip()
        resolved = str(Path(output).expanduser().resolve()) if output else ""
        self._recording_paths[recording_id] = resolved
        info["recording"] = {"id": recording_id, "status": "queued", "path": resolved}

    def recording_status(self, recording_id: int) -> dict[str, Any]:
        """Return the current state of a recording job without waiting."""
        future = self._recording_jobs.get(recording_id)
        if future is None:
            raise KeyError(f"Unknown recording id: {recording_id}")
        result = {
            "id": recording_id,
            "status": "rendering" if future.running() else "queued",
            "path": self._recording_paths[recording_id],
        }
        if not future.done():
            return result
        error = future.exception()
        if error is not None:
            result["status"] = "failed"
            result["error"] = str(error)
        else:
            result.update(status="ready", **_paths(future.result()))
        return result

    def wait_for_recording(
        self, recording_id: int, timeout: float | None = None
    ) -> dict[str, Any]:
        """Wait for one requested video and return its completed description."""
        future = self._recording_jobs.get(recording_id)
        if future is None:
            raise KeyError(f"Unknown recording id: {recording_id}")
        return {"id": recording_id, "status": "ready", **_paths(future.result(timeout=timeout))}

    def wait_for_recordings(self) -> list[dict[str, Any]]:
        """Wait for every recording requested from this environment."""
        return [self.wait_for_recording(recording_id) for recording_id in self._recording_jobs]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._connection is not None:
            try:
                response = self._request("close")
                self._expect_type(response, "ok")
            except (OSError, ProtocolError):
                pass
            self._connection.close()
            self._connection = None
        self._terminate_process()
        if self._recording_executor is not None:
            # Videos still being rendered are finished before the environment is gone.
            self._recording_executor.shutdown(wait=True)
            self._recording_executor = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _request(self, request_type: str, **fields: Any) -> dict[str, Any]:
        if self._connection is None:
            raise ProtocolError("The Godot connection is not available.")
        self._request_id += 1
        request = {"type": request_type, "id": self._request_id, **fields}
        self._connection.send(request)
        response = self._connection.receive()
        if response.get("id") != self._request_id:
            raise ProtocolError("Response id does not match the request id.")
        if response.get("type") == "error":
            error_type = ERROR_TYPES.get(str(response.get("code")), ProtocolError)
            raise error_type(str(response.get("message", "Godot rejected the request.")))
        return response

    def _accept_hello(self, hello: dict[str, Any]) -> None:
        self._expect_type(hello, "hello")
        if hello.get("protocol_version") != 0:
            raise ProtocolError(f"Unsupported protocol version: {hello.get('protocol_version')!r}.")
        if hello.get("env") != self._env_name:
            raise ProtocolError(f"Expected env {self._env_name!r}, received {hello.get('env')!r}.")
        self.description = hello.get("description", {})
        self._configure_spaces()

    def _configure_spaces(self) -> None:
        action = self.description.get("action_space", {})
        if action.get("kind") == "discrete":
            self.action_space = gym.spaces.Discrete(int(action["n"]))
        elif action.get("kind") == "box":
            self.action_space = gym.spaces.Box(
                low=float(action.get("low", -1.0)),
                high=float(action.get("high", 1.0)),
                shape=tuple(action["shape"]),
                dtype=np.float32,
            )
        else:
            raise ProtocolError(f"Unsupported action space: {action!r}.")
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(int(self.description.get("observation_size", 0)),),
            dtype=np.float32,
        )

    @staticmethod
    def _convert_observation(observation: Any) -> Any:
        return np.asarray(observation, dtype=np.float32)

    @staticmethod
    def _convert_info(info: Any) -> dict[str, Any]:
        if not isinstance(info, dict):
            return {}
        return dict(info)

    def _launch_command(
        self,
        *,
        project_path: str | Path | None,
        build_path: str | Path | None,
        godot_path: str | Path | None,
        port: int,
        user_args: tuple[str, ...],
    ) -> list[str]:
        if build_path is not None:
            executable = str(Path(build_path).resolve())
            command = [executable]
        else:
            if project_path is None:
                raise ValueError("project_path is required when build_path is not provided.")
            executable = str(_find_godot(godot_path))
            _ensure_imported(executable, Path(project_path).resolve())
            command = [executable, "--path", str(Path(project_path).resolve())]
        if self.render_mode is None:
            # Stable 60 Hz simulation with real-time synchronization disabled. Godot runs
            # these fixed steps as quickly as the CPU permits and does not render frames.
            command.extend(["--headless", "--fixed-fps", "60"])
        # RL_GODOT_LOG_DIR gives every Godot process its own log file (errors included), named
        # by the Python process and port; by default all processes share the project's one
        # rotating godot.log, so an error printed by one of many parallel runs is lost.
        log_dir = os.environ.get("RL_GODOT_LOG_DIR")
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            command.extend(
                ["--log-file", str(Path(log_dir).resolve() / f"godot-{os.getpid()}-{port}.log")]
            )
        command.extend(["--", f"--rl-port={port}", "--rl-mode=agent", *user_args])
        return command

    def _terminate_process(self) -> None:
        if self._process is None:
            return
        try:
            self._process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=2.0)
        self._process = None

    @staticmethod
    def _expect_type(message: dict[str, Any], expected: str) -> None:
        if message.get("type") != expected:
            raise ProtocolError(f"Expected {expected!r}, received {message.get('type')!r}.")


def _is_imported(project: Path) -> bool:
    cache = project / ".godot"
    return (cache / "uid_cache.bin").is_file() and (cache / "imported").is_dir()


def _ensure_imported(
    executable: str,
    project: Path,
    *,
    timeout: float = 600.0,
    run: Callable[..., Any] = subprocess.run,
) -> None:
    """Import a Godot project once before its first launch.

    A fresh checkout has no ``.godot/`` cache (it is not versioned). Without the script class
    cache and the imported resources, the project cannot run headless and never connects.
    A lock file stops two environments starting together from importing at the same time.
    """
    if not (project / "project.godot").is_file() or _is_imported(project):
        return
    lock = project / ".rl-import.lock"
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            # Another environment is importing; wait for it, or take over a stale lock.
            if _is_imported(project):
                return
            if time.monotonic() > deadline:
                lock.unlink(missing_ok=True)
                deadline = time.monotonic() + timeout
            time.sleep(0.5)
    try:
        if _is_imported(project):
            return
        from .replay import _hidden_process_options

        completed = run(
            [executable, "--headless", "--import", "--path", str(project)],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            **_hidden_process_options(),
        )
        if not _is_imported(project):
            details = (completed.stderr or completed.stdout or "").strip()[-2000:]
            raise RuntimeError(f"Godot could not import the project at {project}: {details}")
    finally:
        lock.unlink(missing_ok=True)


def _find_godot(explicit: str | Path | None) -> Path:
    if explicit is not None:
        candidate = Path(explicit)
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Godot executable not found: {candidate}")
    environment_path = os.environ.get("GODOT")
    if environment_path and Path(environment_path).is_file():
        return Path(environment_path).resolve()
    for name in ("godot4", "godot"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    program_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
    candidates = sorted(program_files.glob("Godot_v*/Godot_v*_win64.exe"), reverse=True)
    if candidates:
        return candidates[0].resolve()
    raise FileNotFoundError("Godot 4 was not found. Pass godot_path=... or set GODOT.")
