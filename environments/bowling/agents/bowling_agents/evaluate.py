"""Score a saved bowler on the test throws, or film one of its throws.

    python -m bowling_agents.evaluate checkpoints/sac.zip
    python -m bowling_agents.evaluate checkpoints/dqn.pt --record throw.mp4 --seed 30000002

Scoring plays one deterministic throw from each of the 100 fixed test positions and prints
the averages. ``--record`` plays a single throw and renders it (needs FFmpeg on PATH).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bowling_env import BowlingEnv

from .evaluation import TEST_SEEDS, evaluate, load_policy, throw_result


def record_throw(env, policy, seed, request, deterministic=True):
    """Play one throw with a recording request; return (its result, the finished recording)."""
    state, info = env.reset(seed=seed, options={"recording": request})
    ended = False
    while not ended:
        action = policy.predict(state, deterministic=deterministic)[0]
        state, _, terminated, truncated, info = env.step(action)
        ended = terminated or truncated
    return throw_result(info), env.unwrapped.wait_for_recording(info["recording"]["id"])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path, help="A SAC .zip or a DQN .pt file.")
    parser.add_argument("--throws", type=int, default=len(TEST_SEEDS), help="Test throws to score.")
    parser.add_argument("--output", type=Path, help="Write every throw's result to this JSON file.")
    parser.add_argument("--record", type=Path, help="Film one throw to this .mp4 or .gif instead.")
    parser.add_argument("--seed", type=int, default=TEST_SEEDS[0], help="The filmed throw's start.")
    parser.add_argument(
        "--layout",
        default="director",
        choices=("director", "single", "grid", "picture_in_picture", "separate"),
    )
    parser.add_argument("--cameras", nargs="+", default=["bowler", "follow", "side", "pins"])
    parser.add_argument("--godot-path")
    args = parser.parse_args()
    if not 0 < args.throws <= len(TEST_SEEDS):
        parser.error(f"--throws must be between 1 and {len(TEST_SEEDS)}.")
    policy = load_policy(args.checkpoint)
    with BowlingEnv(godot_path=args.godot_path) as env:
        if args.record:
            request = {
                "format": args.record.suffix.lstrip(".") or "mp4",
                "path": str(args.record),
                "layout": args.layout,
                "cameras": args.cameras,
                "overlay": False,
            }
            result, recording = record_throw(env, policy, args.seed, request)
            print(json.dumps({"throw": result, "recording": recording["path"]}, indent=2))
            return
        result = evaluate(policy, env, TEST_SEEDS[: args.throws])
    print(json.dumps(result["summary"], indent=2))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
