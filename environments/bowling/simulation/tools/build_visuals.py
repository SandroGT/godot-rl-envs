"""Regenerate the static bowling-venue visuals and optionally render inspection shots.

Usage (from anywhere):
    python environments/bowling/simulation/tools/build_visuals.py [--capture DIR] [--godot PATH]

Steps:
    1. tools/generate_textures.gd  bakes the procedural PNG textures (+ import settings)
    2. godot --import               imports them so scenes can reference them (on a clean
                                    checkout it reports the not-yet-generated meshes as missing)
    3. tools/build_venue.gd         writes meshes, materials and scenes/venue/*.tscn
    4. tools/capture_views.gd       (with --capture) renders every camera to PNG files
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

SIMULATION_DIR = Path(__file__).resolve().parent.parent


def find_godot(explicit: str | None) -> str:
    if explicit:
        return explicit
    if os.environ.get("GODOT"):
        return os.environ["GODOT"]
    for name in ("godot4", "godot"):
        found = shutil.which(name)
        if found:
            return found
    program_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
    candidates = sorted(program_files.glob("Godot*/Godot_v*_win64_console.exe"), reverse=True)
    if candidates:
        return str(candidates[0])
    sys.exit("Godot 4 was not found. Pass --godot PATH or set GODOT.")


def run(godot: str, *arguments: str) -> None:
    command = [godot, "--path", str(SIMULATION_DIR), *arguments]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--godot", help="Godot 4 executable (defaults to $GODOT or PATH)")
    parser.add_argument("--capture", type=Path, help="render every camera into this directory")
    parser.add_argument(
        "--resolution", default="1600x900", help="capture resolution, e.g. 1920x1080"
    )
    parser.add_argument(
        "--skip-textures", action="store_true", help="reuse the existing PNG textures"
    )
    args = parser.parse_args()
    godot = find_godot(args.godot)

    if not args.skip_textures:
        run(godot, "--headless", "--script", "res://tools/generate_textures.gd")
        run(godot, "--headless", "--import")
    run(godot, "--headless", "--script", "res://tools/build_venue.gd")
    if args.capture:
        run(
            godot,
            "--resolution",
            args.resolution,
            "--script",
            "res://tools/capture_views.gd",
            "--",
            f"--out={args.capture.resolve()}",
        )


if __name__ == "__main__":
    main()
