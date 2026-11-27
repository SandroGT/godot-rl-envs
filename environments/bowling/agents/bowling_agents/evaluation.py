"""Scoring throws: what happened in one, averages over many, and which checkpoint is best."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np

from bowling_env.rewards import ball_entered_lane, lane_progress

# Fixed starting positions. Validation throws choose the best checkpoint of a run; test throws
# are only ever used to report a finished policy.
VALIDATION_SEEDS = range(10_000_000, 10_000_020)
TEST_SEEDS = range(30_000_000, 30_000_100)


def throw_result(info):
    """The outcome of a finished throw, from the last step's ``info``."""
    release = next(
        (event for event in info.get("events", []) if event["type"] == "ball_released"), None
    )
    return {
        "pins": 0 if info["is_foul"] else info["pins_down_this_throw"],
        "progress": lane_progress(info),
        "entered_lane": ball_entered_lane(info),
        "foul": bool(info["is_foul"]),
        "foul_reason": info.get("foul_reason") or None,
        "released": bool(info.get("release")),
        "control_decisions": info["telemetry"]["decision_step"],
        "release_head_height": release["body"]["Head"]["position"][1] if release else None,
    }


def summarize(rows):
    """Averages over throws (each a ``throw_result`` plus its ``return``)."""
    if not rows:
        return {"episodes": 0}

    def rate(condition):
        return float(np.mean([condition(row) for row in rows]))

    return {
        "episodes": len(rows),
        "pins": float(np.mean([row["pins"] for row in rows])),
        "hit_rate": rate(lambda row: row["pins"] > 0),
        "strike_rate": rate(lambda row: row["pins"] == 10),
        "progress": float(np.mean([row["progress"] for row in rows])),
        "lane_entry_rate": rate(lambda row: row["entered_lane"]),
        "release_rate": rate(lambda row: row["released"]),
        "foul_rate": rate(lambda row: row["foul"]),
        "no_throw_rate": rate(lambda row: row["foul_reason"] == "release_timeout"),
        "fall_rate": rate(lambda row: row["foul_reason"] == "fell"),
        "control_decisions": float(np.mean([row["control_decisions"] for row in rows])),
        "return": float(np.mean([row["return"] for row in rows])),
    }


def evaluate(policy, env, seeds):
    """Play one deterministic throw per seed. ``policy.predict(state, deterministic=True)``
    must return the action first, as Stable-Baselines3 models do."""
    rows = []
    for seed in seeds:
        state, info = env.reset(seed=seed)
        total_return, ended = 0.0, False
        while not ended:
            state, reward, terminated, truncated, info = env.step(
                policy.predict(state, deterministic=True)[0]
            )
            total_return += reward
            ended = terminated or truncated
        rows.append({"seed": seed, **throw_result(info), "return": total_return})
    return {"summary": summarize(rows), "episodes": rows}


def checkpoint_score(result):
    """How a run ranks its checkpoints: legal pins plus legal lane progress on the validation
    throws (a foul counts as zero); ties are broken by the mean return. Lane progress tells
    early policies apart while they all score zero pins."""
    rows = result["episodes"]
    legal = np.mean([row["pins"] + row["progress"] if not row["foul"] else 0.0 for row in rows])
    return float(legal), float(result["summary"]["return"])


class TrainingThrows(gym.Wrapper):
    """Training episodes: every reset draws a new starting position, and the outcomes of the
    last 200 throws are kept for progress reports."""

    def __init__(self, env, seed):
        super().__init__(env)
        self.rng = np.random.default_rng(seed)
        self.recent = deque(maxlen=200)
        self.all_episodes = 0
        self.episode_return = 0.0

    def reset(self, **kwargs):
        kwargs["seed"] = int(self.rng.integers(0, 1_000_000))
        self.episode_return = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        result = self.env.step(action)
        self.episode_return += float(result[1])
        if result[2] or result[3]:
            self.recent.append({**throw_result(result[4]), "return": self.episode_return})
            self.all_episodes += 1
        return result


def load_policy(path):
    """Load a saved SAC (.zip) or DQN (.pt) policy for evaluation."""
    path = Path(path)
    if path.suffix == ".pt":
        from .dqn.agent import BranchingDQN

        return BranchingDQN.load(path)
    from stable_baselines3 import SAC

    return SAC.load(path, device="cpu")
