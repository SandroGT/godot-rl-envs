# Adding an environment

An environment is a folder under `environments/` with these parts:

```text
environments/<name>/
  README.md         the environment's page: task, state, actions, rewards, quick start
  simulation/       Godot project
  gym/              <name>_env: the Gymnasium environment
  agents/           <name>_agents: example agents
  checkpoints/      trained agents and their metadata
  media/            pictures and clips
  docs/             reference details
```

Read [how it works](how-it-works.md) first. [Bowling](../environments/bowling/README.md) is
the working example of everything below.

## 1. The Godot project

Copy the addon from `common/simulation-bridge/addons/rl_bridge/` into the project's
`addons/rl_bridge/` and register `rl_bridge.gd` as an autoload. Godot resources must live
inside the project, so each simulation carries its own copy; keep the copies identical.

The project's main scene is the environment. Its root node implements these methods, which
the addon calls:

| Method | Required | What it does |
|---|---|---|
| `_rl_describe() -> Dictionary` | yes | Describes the environment (see below). Sent to Python once, on connection. |
| `_rl_reset(seed: int, options: Dictionary) -> Dictionary` | yes | Resets the scene and returns `{"obs": [...], "info": {...}}`. |
| `_rl_apply_action(action)` | yes | Applies one decision. |
| `_rl_observe() -> Dictionary` | yes | Returns `{"obs", "reward", "terminated", "truncated", "info"}` once the decision's physics ticks have run. |
| `_rl_validate_action(action) -> Dictionary` | no | Returns `{}` if the action is valid, or `{"code": "invalid_action", "message": "..."}`. |
| `_rl_transition_ready() -> bool` | no | Return `false` to keep simulating before a step is answered. |

`_rl_describe()` returns at least:

```gdscript
{
    "env": "my-env",                 # must match the name the Python class expects
    "env_version": "0.1.0",
    "observation_size": 12,          # length of the flat "obs" array
    "action_space": {"kind": "box", "shape": [3], "low": -1.0, "high": 1.0},
    "control_physics_ticks": 2,      # physics ticks per decision
}
```

A discrete action space is `{"kind": "discrete", "n": 4}`. Anything else in the description is
passed through to Python as `env.description`.

The `reward` returned by `_rl_observe()` can simply be `0.0`: rewards are computed in Python
from `info`. Put named facts in `info` rather than making Python read values out of the flat
observation array.

### Recording

Recording needs one more method. With it, the addon captures every episode that asks for a
recording and the Python side can render it; the environment writes no recording code.

| Method | Required | What it does |
|---|---|---|
| `_rl_replay_bodies() -> Dictionary` | for recording | The bodies to film: `{node path: node}`. The path is the one the node has in a freshly loaded scene, relative to the scene's root. |
| `_rl_telemetry() -> Dictionary` | no | Values stored with every recorded frame, for the overlay and for the hooks below. |
| `_rl_replay_overlay(telemetry) -> String` | no | The text shown over a frame when a video is rendered with its overlay. |
| `_rl_replay_started(replay, camera_name)` | no | Called once when a replay is rendered. Use it to hide interface nodes and to set up cameras. |
| `_rl_replay_frame(frame_index, frame)` | no | Called for every rendered frame, after the bodies are placed: for example to move a camera. |

List the camera names a recording may ask for in the description's `"cameras"`. Without
`_rl_replay_started`, the addon films with the `Camera3D` node whose name matches the
requested one (in any letter case). With it, the environment chooses the camera itself; that
is also how an environment offers cameras that exist only in replays, or a `director` layout
with its own cuts.

## 2. The Python environment

Subclass `rl_bridge.GodotEnv` and pass the environment's name and project path:

```python
from pathlib import Path
from rl_bridge import GodotEnv


class MyEnv(GodotEnv):
    def __init__(self, *, godot_path=None, render_mode=None, timeout=30.0):
        super().__init__(
            env_name="my-env",
            project_path=Path(__file__).resolve().parents[2] / "simulation",
            godot_path=godot_path,
            render_mode=render_mode,
            timeout=timeout,
        )

    def step(self, action):
        observation, _, terminated, truncated, info = super().step(action)
        return observation, my_reward(info), terminated, truncated, info
```

`GodotEnv` builds `action_space` and `observation_space` from the description; set them
yourself after `super().__init__()` if the environment transforms its observations. Recording
requests, the video queue and `wait_for_recording` are inherited. Keep the reward in a
readable module of its own and report its terms in `info`.

## 3. Packaging

Give `gym/` and `agents/` a `pyproject.toml` each (the environment depends on `rl-bridge`, the
agents on the environment), then add both folders to the workspace members, test paths and
tool paths in the root `pyproject.toml`.

## 4. Before it is listed

- Tests for the Python rules that need no simulation, and at least one test that plays an
  episode in the real one.
- The environment's README, with the task, the state and action tables, the reward and how to
  run it.
- Its speed (decisions per second, and how many times faster than real time), and whether its
  episodes are independent of the ones played before them.
- Checkpoints with their metadata: algorithm, network, every hyperparameter, how long they
  trained, how they were selected and their test scores.
- A row in the root README's table of environments.

## The wire protocol

Python listens on `127.0.0.1` and Godot connects. Every message is a 4-byte little-endian
length followed by that many bytes of UTF-8 JSON. Godot first sends `hello`; afterwards every
exchange is a request from Python and one response carrying the request's `id`.

| Request | Fields | Response |
|---|---|---|
| | | `hello`: `protocol_version` (0), `env`, `env_version`, `godot_version`, `description` |
| `reset` | `seed`, `options` | `reset_result`: `obs`, `info` |
| `step` | `action` | `step_result`: `obs`, `reward`, `terminated`, `truncated`, `info` |
| `close` | | `ok`, then Godot quits |
| any | | `error`: `code` (`invalid_action`, `episode_finished`, `not_reset`, `bad_request`), `message` |

A recording is requested in `reset`'s `options["recording"]`. The step that ends a recorded
episode carries the replay in `info["replay"]`: `{"version": 1, "physics_fps": 60, "bodies":
[node paths], "frames": [...]}`, where each frame has a `"transforms"` list (position and
quaternion per body) and its `"telemetry"`.

Godot is started with `--rl-port=<port> --rl-mode=agent` after `--`. Replay rendering starts it
with `--rl-mode=replay --rl-replay=<file>` and camera, frame-rate, overlay and caption
arguments.
