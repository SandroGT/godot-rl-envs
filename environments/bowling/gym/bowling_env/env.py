"""The bowling environment: one throw at a full rack by a physical 13-body bowler."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from rl_bridge import GodotEnv
from rl_bridge.errors import ProtocolError

from .rewards import DECISIONS, FOUL_PENALTY, reward_terms, total

RELEASE_THRESHOLD = 0.8
FALL_HEIGHT = 1.0  # Metres; the head of the standing bowler is at 1.75 m.
STATE_SCALE = 5.0


def encode_state(measurements: Any, decision: int) -> np.ndarray:
    """The 206 spatial measurements squashed into (-1, 1), followed by the control time left."""
    remaining = 1.0 - min(decision, DECISIONS) / DECISIONS
    squashed = np.tanh(np.asarray(measurements) / STATE_SCALE)
    return np.concatenate([squashed, [remaining]]).astype(np.float32)


class BowlingEnv(GodotEnv):
    """One episode is one throw. The bowler has at most 60 decisions to let go of the ball.

    **Action**: 27 numbers in [-1, 1]. The first 26 are target angles, one per controlled joint
    axis, scaled to that axis's range (-1 its lower limit, +1 its upper limit, 0 is 0 degrees).
    The last one releases the ball when it is above 0.8.

    **State**: 207 numbers in [-1, 1]: the simulation's 206 spatial measurements (body parts,
    joint angles, ball, pins, foul line), each squashed with ``tanh(value / 5)``, and the
    fraction of control time left.

    **Reward**: see ``bowling_env.rewards``. ``info["reward_terms"]`` gives each term.

    **Episode end**: the throw has settled, a foul (crossing the foul line, missing the release
    deadline, or the head dropping below 1 m while still holding the ball), or the 8-second
    limit on the roll. ``terminated`` is true in all of them; ``info["physics_timeout"]`` marks
    the last one.

    ``info`` also carries the simulation's named facts (body parts, ball, pins, release,
    events, ...). The policy never sees them.

    One environment owns one Godot process; ``reset`` reuses it and ``close`` (or leaving a
    ``with`` block) shuts it down.
    """

    def __init__(
        self,
        *,
        godot_path: str | Path | None = None,
        project_path: str | Path | None = None,
        build_path: str | Path | None = None,
        render_mode: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._events: list[dict[str, Any]] = []
        if project_path is None and build_path is None:
            project_path = Path(__file__).resolve().parents[2] / "simulation"
        super().__init__(
            env_name="bowling",
            project_path=project_path,
            build_path=build_path,
            godot_path=godot_path,
            render_mode=render_mode,
            timeout=timeout,
        )
        measurements = int(self.description.get("observation_size", 0))
        controls = tuple(self.description.get("action_space", {}).get("shape", ()))
        if measurements != 206 or controls != (27,):
            self.close()
            raise ProtocolError(
                f"Unexpected simulation interface: {measurements} measurements, "
                f"action shape {controls}."
            )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (27,), np.float32)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (measurements + 1,), np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Start a throw. ``options={"recording": {...}}`` films it (see the README)."""
        self._events = []
        measurements, info = super().reset(seed=seed, options=options)
        return encode_state(measurements, info["telemetry"]["decision_step"]), info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        controls = np.array(action, dtype=np.float32, copy=True)
        controls[-1] = 1.0 if action[-1] > RELEASE_THRESHOLD else -1.0
        measurements, _, terminated, truncated, info = super().step(controls)
        terms = reward_terms(info)
        # Events arrive with the step that produced them; the episode's info keeps them all.
        self._events += info.get("events", [])
        info["events"] = list(self._events)
        fallen = info["body"]["Head"]["position"][1] < FALL_HEIGHT
        if not (terminated or truncated) and info["phase"] == "control" and fallen:
            # You cannot bowl from the floor: a fall with the ball in hand ends the throw.
            info["is_foul"], info["foul_reason"] = True, "fell"
            terms = dict.fromkeys(terms, 0.0) | {"penalty": -FOUL_PENALTY}
            terminated = True
            self._film_the_fall(controls, info)
            self._finished = True
        reward = total(terms)
        info["reward_terms"] = terms
        # The roll's time limit is treated as an ending, so nothing bootstraps past it.
        info["physics_timeout"] = truncated
        state = encode_state(measurements, info["telemetry"]["decision_step"])
        return state, reward, terminated or truncated, False, info

    def _film_the_fall(self, controls: np.ndarray, info: dict[str, Any]) -> None:
        """A fall ends the episode before the simulation ends the throw, so there is no replay
        to film yet. When a recording was requested, keep the last targets, ball held, until
        the simulation ends the throw: the video then shows the fall completing."""
        if not self._recording_request:
            return
        held = controls.copy()
        held[-1] = -1.0
        while "recording" not in info:
            _, _, ended, cut, tail = super().step(held)
            if "recording" in tail:
                info["recording"] = tail["recording"]
            elif ended or cut:
                raise RuntimeError("The simulation ended the throw without a replay.")
