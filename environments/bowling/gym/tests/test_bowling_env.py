"""The rules BowlingEnv adds, with the simulation replaced by canned responses, and one
throw in the real simulation when Godot is installed."""

import json
import shutil
from unittest.mock import patch

import numpy as np
import pytest

from bowling_env import RELEASE_THRESHOLD, BowlingEnv, encode_state
from rl_bridge import GodotEnv
from rl_bridge.env import _find_godot


def unstarted_env():
    env = object.__new__(BowlingEnv)
    env._recording_request = None
    env._events = []
    env._finished = False
    return env


def response(head=1.75, phase="control", terminated=False, **changes):
    info = {
        "phase": phase,
        "is_foul": False,
        "foul_reason": "",
        "pins_down_this_throw": 0,
        "body": {"Head": {"position": [0.0, head, 12.0]}, "Torso": {"rotation": [0, 0, 0, 1]}},
        "release": {},
        "ball_trajectory": [],
        "telemetry": {"decision_step": 3},
        "events": [{"type": "control_step"}],
    } | changes
    return np.zeros(206, np.float32), 0.0, terminated, False, info


def test_state_is_squashed_measurements_plus_the_clock():
    state = encode_state(np.full(206, 5.0, np.float32), decision=15)
    assert state.shape == (207,) and state.dtype == np.float32
    assert state[0] == pytest.approx(np.tanh(1.0))
    assert state[-1] == pytest.approx(0.75)
    assert encode_state(np.zeros(206), decision=90)[-1] == 0.0


@pytest.mark.parametrize("value, sent", [(0.79, -1.0), (RELEASE_THRESHOLD, -1.0), (0.81, 1.0)])
def test_release_needs_more_than_the_threshold(value, sent):
    env, action = unstarted_env(), np.zeros(27, np.float64)
    action[-1] = value
    with patch.object(GodotEnv, "step", return_value=response()) as step:
        env.step(action)
    assert step.call_args.args[0][-1] == sent
    assert action[-1] == value  # The caller's action is not modified.


def test_a_fall_while_holding_the_ball_ends_the_throw_as_a_foul():
    env = unstarted_env()
    with patch.object(GodotEnv, "step", return_value=response(head=0.9)):
        _, reward, terminated, truncated, info = env.step(np.zeros(27, np.float32))
    assert terminated and not truncated and reward == -1.0
    assert info["is_foul"] and info["foul_reason"] == "fell"
    assert info["reward_terms"]["penalty"] == -1.0 and info["reward_terms"]["upright"] == 0.0
    assert env._finished


def test_events_accumulate_and_the_roll_time_limit_is_an_ending():
    env = unstarted_env()
    with patch.object(GodotEnv, "step", return_value=response()):
        env.step(np.zeros(27, np.float32))
    measurements, reward, _, _, info = response(phase="terminal")
    with patch.object(GodotEnv, "step", return_value=(measurements, reward, False, True, info)):
        _, _, terminated, truncated, info = env.step(np.zeros(27, np.float32))
    assert terminated and not truncated and info["physics_timeout"]
    assert len(info["events"]) == 2


def godot_available():
    try:
        _find_godot(None)
    except FileNotFoundError:
        return False
    return True


needs_godot = pytest.mark.skipif(not godot_available(), reason="needs a Godot 4 executable")


@needs_godot
def test_a_throw_in_the_real_simulation():
    with BowlingEnv() as env:
        assert env.observation_space.shape == (207,) and env.action_space.shape == (27,)
        state, info = env.reset(seed=5)
        assert state.shape == (207,) and state[-1] == 1.0 and np.all(np.abs(state) <= 1)
        hold = np.r_[np.zeros(26), -1.0].astype(np.float32)
        for _ in range(10):
            state, reward, terminated, truncated, info = env.step(hold)
            assert not terminated and 0 <= reward <= 0.25 / 60
        # Flat feet: the soles keep the shins at their standing height.
        for leg in ("LowerLegL", "LowerLegR"):
            assert 0.2 < info["body"][leg]["position"][1] < 0.3
        release = hold.copy()
        release[-1] = 1.0
        state, reward, terminated, truncated, info = env.step(release)
        assert terminated and info["phase"] == "terminal" and info["release"]
        assert reward == pytest.approx(sum(info["reward_terms"].values()))
        # The same seed gives the same starting position.
        first, _ = env.reset(seed=5)
        again, _ = env.reset(seed=5)
        np.testing.assert_array_equal(first, again)


@needs_godot
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg on PATH")
def test_a_fall_is_still_filmed(tmp_path):
    with BowlingEnv() as env:
        video = tmp_path / "fall.mp4"
        request = {"format": "mp4", "path": str(video), "size": [320, 180], "fps": 12}
        env.reset(seed=1, options={"recording": request})
        collapse = np.r_[np.full(26, -1.0), -1.0].astype(np.float32)
        info = {}
        for _ in range(60):
            _, _, terminated, _, info = env.step(collapse)
            if terminated:
                break
        assert info["foul_reason"] == "fell"
        recording = env.wait_for_recording(info["recording"]["id"])
        assert recording["status"] == "ready" and video.stat().st_size > 0


@needs_godot
def test_a_recorded_throw_holds_every_body_once_per_physics_tick(tmp_path):
    with BowlingEnv() as env:
        replay_file = tmp_path / "throw.replay.json"
        env.reset(seed=3, options={"recording": {"path": str(replay_file)}})
        hold = np.r_[np.zeros(26), -1.0].astype(np.float32)
        for _ in range(4):
            env.step(hold)
        release = hold.copy()
        release[-1] = 1.0
        _, _, terminated, _, info = env.step(release)
        assert terminated
        env.wait_for_recording(info["recording"]["id"])
    replay = json.loads(replay_file.read_text(encoding="utf-8"))
    assert len(replay["bodies"]) == 24 and replay["bodies"][0] == "Ball"  # Ball, 10 pins, 13 parts.
    frames = replay["frames"]
    held = [frame for frame in frames if frame["telemetry"]["ball_held"]]
    assert len(held) == 1 + 2 * 4  # The reset, then two physics ticks per decision.
    assert all(len(frame["transforms"]) == 24 for frame in frames)
    ball = [frame["transforms"][0] for frame in held]
    assert all(a != b for a, b in zip(ball, ball[1:]))  # No frame is recorded twice.
