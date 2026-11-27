from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

LAYOUTS = ("single", "grid", "picture_in_picture", "director", "separate")


def _hidden_process_options() -> dict[str, Any]:
    """Keep offline renderers and encoders out of the desktop UI on Windows."""
    if os.name != "nt":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": startupinfo,
        "creationflags": subprocess.CREATE_NO_WINDOW,
    }


def _hold_seconds(seconds: float) -> float:
    if not math.isfinite(seconds) or not 0 <= seconds <= 30:
        raise ValueError("Hold durations must be between 0 and 30 seconds.")
    return seconds


def _with_initial_hold(replay: dict[str, Any], seconds: float) -> dict[str, Any]:
    """Pad presentation frames only; leave captured physics and telemetry untouched."""
    seconds = _hold_seconds(seconds)
    frames = replay.get("frames", [])
    count = round(seconds * max(1, int(replay.get("physics_fps", 60))))
    return {**replay, "frames": ([frames[0]] * count + frames) if frames else []}


def _with_final_hold(replay: dict[str, Any], seconds: float) -> dict[str, Any]:
    """Repeat the last captured frame, so the outcome of the episode stays on screen."""
    seconds = _hold_seconds(seconds)
    frames = replay.get("frames", [])
    count = round(seconds * max(1, int(replay.get("physics_fps", 60))))
    return {**replay, "frames": (frames + [frames[-1]] * count) if frames else []}


def _layout(request: dict[str, Any]) -> tuple[str, list[str]]:
    """Validated layout name and camera list for a recording request."""
    # An empty name means the current camera of the scene.
    cameras = [str(camera) for camera in request.get("cameras") or [request.get("camera", "")]]
    if not cameras:
        raise ValueError("A recording needs at least one camera.")
    layout = str(request.get("layout", "single" if len(cameras) == 1 else "grid"))
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown recording layout {layout!r}; expected one of {LAYOUTS}.")
    if layout == "single" and len(cameras) != 1:
        raise ValueError("The single layout renders exactly one camera; use grid or separate.")
    if layout == "picture_in_picture" and len(cameras) != 2:
        raise ValueError("Picture-in-picture needs two cameras: the main view, then the inset.")
    return layout, cameras


def _even(value: int) -> int:
    """H.264 needs even frame sizes."""
    return max(2, value - value % 2)


def _grid(count: int, width: int, height: int) -> tuple[int, int, str]:
    """Tile size and FFmpeg xstack layout: near-square grid, every tile at the output's aspect.

    Two cameras sit side by side at half size; three or four fill a 2x2 grid (an empty
    quadrant stays black).
    """
    columns = math.ceil(math.sqrt(count))
    tile_width, tile_height = _even(width // columns), _even(height // columns)
    positions = [
        f"{(index % columns) * tile_width}_{(index // columns) * tile_height}"
        for index in range(count)
    ]
    return tile_width, tile_height, "|".join(positions)


def _output_paths(output: Path, layout: str, cameras: list[str]) -> list[Path]:
    """One file, or with the separate layout one file per camera beside the requested path."""
    if layout != "separate":
        return [output]
    return [output.with_name(f"{output.stem}-{camera}{output.suffix}") for camera in cameras]


def render_replay(
    replay: dict[str, Any],
    request: dict[str, Any],
    *,
    godot_executable: str | Path,
    project_path: str | Path,
) -> Path | list[Path]:
    """Render one transform replay and return the requested artifact path.

    Layouts: ``single`` (one camera), ``grid`` (all cameras in one picture),
    ``picture_in_picture`` (the second camera inset in the first), ``separate`` (one file per
    camera, returned as a list) and ``director`` (one view whose cuts the environment chooses
    itself; ``cameras`` are ignored). Every view comes from the same captured replay, so all
    views show the same episode. Rendering never reruns physics.
    """
    output_value = str(request.get("path", "")).strip()
    if not output_value:
        raise ValueError("A recording output path is required.")
    output = Path(output_value).expanduser()
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output_format = str(request.get("format", output.suffix.lstrip(".") or "mp4")).lower()
    fps = max(1, min(60, int(request.get("fps", 30))))
    size = request.get("size", [1280, 720])
    width, height = _even(int(size[0])), _even(int(size[1]))
    layout, cameras = _layout(request)
    overlay = bool(request.get("overlay", True))
    caption = str(request.get("caption", ""))

    if output_format == "replay":
        output.write_text(json.dumps(replay, separators=(",", ":")), encoding="utf-8")
        return output
    if output_format not in ("mp4", "gif"):
        raise ValueError(f"Unsupported recording format: {output_format!r}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("FFmpeg is required to create GIF or MP4 recordings.")

    with tempfile.TemporaryDirectory(prefix="rl-replay-") as temporary_directory:
        temporary = Path(temporary_directory)
        replay_path = temporary / "episode.replay.json"
        presentation = _with_final_hold(
            _with_initial_hold(replay, float(request.get("initial_hold_seconds", 2.0))),
            float(request.get("final_hold_seconds", 0.0)),
        )
        replay_path.write_text(json.dumps(presentation, separators=(",", ":")), encoding="utf-8")
        movies_made: list[Path] = []

        # Each view renders at the full requested size; the project's window settings may
        # override smaller sizes anyway. FFmpeg scales views into tiles or insets afterwards.
        def godot(camera: str, view_overlay: bool, text: str, text_size: int = 28):
            movie = temporary / f"view-{len(movies_made)}-{camera}.avi"
            movies_made.append(movie)
            command = [
                str(Path(godot_executable).resolve()),
                "--path",
                str(Path(project_path).resolve()),
                "--position",
                "-10000,-10000",
                "--write-movie",
                str(movie),
                "--fixed-fps",
                str(fps),
                "--resolution",
                f"{width}x{height}",
                "--disable-vsync",
                "--",
                "--rl-mode=replay",
                f"--rl-replay={replay_path}",
                f"--rl-output-fps={fps}",
                f"--rl-camera={camera}",
                f"--rl-overlay={'true' if view_overlay else 'false'}",
                f"--rl-caption={text}",
                f"--rl-caption-size={text_size}",
            ]
            completed = subprocess.run(
                command, capture_output=True, text=True, check=False, **_hidden_process_options()
            )
            if completed.returncode != 0 or not movie.is_file():
                details = (completed.stderr or completed.stdout).strip()
                raise RuntimeError(f"Godot replay rendering failed: {details}")
            return movie

        def encode(inputs: list[Path], target: Path, video_filter: str | None = None) -> None:
            command = [ffmpeg, "-y"]
            for movie in inputs:
                command += ["-i", str(movie)]
            graph = video_filter or "[0:v]null[v]"
            if output_format == "gif":
                graph += ";[v]split[a][b];[a]palettegen[p];[b][p]paletteuse[g]"
                command += ["-filter_complex", graph, "-map", "[g]"]
            else:
                command += ["-filter_complex", graph, "-map", "[v]", "-an", "-c:v", "libx264"]
                command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]
            encoded = subprocess.run(
                command + [str(target)],
                capture_output=True,
                text=True,
                check=False,
                **_hidden_process_options(),
            )
            if encoded.returncode != 0 or not target.is_file():
                raise RuntimeError(f"FFmpeg encoding failed: {encoded.stderr.strip()}")

        full_size = f"[0:v]scale={width}:{height}[v]"
        if layout in ("single", "director"):
            camera = "director" if layout == "director" else cameras[0]
            encode([godot(camera, overlay, caption)], output, full_size)
            return output
        if layout == "separate":
            targets = _output_paths(output, layout, cameras)
            for camera, target in zip(cameras, targets):
                encode([godot(camera, overlay, caption or camera)], target, full_size)
            return targets
        if layout == "picture_in_picture":
            main = godot(cameras[0], overlay, caption)
            inset = godot(cameras[1], False, cameras[1], 72)
            encode(
                [main, inset],
                output,
                f"[0:v]scale={width}:{height}[m];"
                f"[1:v]scale={_even(width // 3)}:{_even(height // 3)}[i];"
                "[m][i]overlay=W-w-16:H-h-16[v]",
            )
            return output
        tile_width, tile_height, positions = _grid(len(cameras), width, height)
        columns = width // tile_width
        movies = [
            godot(camera, overlay and index == 0, camera, 28 * columns)
            for index, camera in enumerate(cameras)
        ]
        scaled = ";".join(
            f"[{index}:v]scale={tile_width}:{tile_height}[t{index}]" for index in range(len(movies))
        )
        tiles = "".join(f"[t{index}]" for index in range(len(movies)))
        if len(movies) == 1:
            graph = f"{scaled};[t0]null[v]"
        else:
            stack = f"xstack=inputs={len(movies)}:layout={positions}:fill=black[v]"
            graph = f"{scaled};{tiles}{stack}"
        encode(movies, output, graph)
        return output
