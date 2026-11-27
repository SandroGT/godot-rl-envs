# How it works

Every environment is a Godot project plus a Python package, joined by a small bridge that
lives in [`common/`](../common/README.md). This page describes what the bridge does for all
of them. What a particular environment simulates, measures and rewards is described in its
own folder.

```text
Python process                                   Godot process (one per environment)
┌────────────────────────────────────┐           ┌──────────────────────────────────────┐
│ agent and training code            │           │ environment scene                    │
│   │  reset() / step(action)        │           │   physics, measurements, episode end │
│   ▼                                │           │   ▲                                  │
│ environment package                │           │   │ hooks called by the addon        │
│   state, reward, extra rules       │           │   │                                  │
│   ▼                                │  local    │ rl_bridge addon                      │
│ rl_bridge.GodotEnv                 │◄─────────►│   connection, stepping, recording    │
│   launches Godot, Gymnasium base   │  socket   │                                      │
└────────────────────────────────────┘           └──────────────────────────────────────┘
```

## One Godot process per environment

Creating an environment in Python opens a free local port, starts Godot on the environment's
project and waits for it to connect back. Godot's first message describes the environment (its
action space, the size of its observations, its cameras); Python checks it and builds the
Gymnasium spaces from it.

The process stays alive for the whole life of the environment. `reset()` resets the scene
inside it; `close()`, or leaving a `with` block, asks Godot to quit and stops the process if it
does not. One environment plays one episode at a time. To run episodes in parallel, create
several environments: each one gets its own Godot process and port.

## The simulation waits for the agent

Godot's scene tree is paused whenever it is waiting for Python. A `step(action)` applies the
action, lets the physics run for the number of ticks one decision lasts, sends back the
observation and pauses again. Nothing moves while the policy computes, so the result does not
depend on how fast the Python side is.

An environment decides how many physics ticks a decision lasts. It can also hold a step's
answer back until something has happened in the simulation, so that a long stretch in which
the agent has nothing to decide counts as a single step.

## Faster than real time

For training, Godot runs with `--headless --fixed-fps 60`. There is no window and nothing is
rendered. Every physics tick still represents 1/60 of a second, but ticks are computed as fast
as the CPU allows instead of being synchronized with a clock. How many times faster than real
time that is depends on the scene; each environment's documentation gives its own figure.

`render_mode="human"` starts Godot with a window at real-time speed instead, for watching.

## Rewards live in Python

The simulation reports what happened, as measurements and named facts. The environment
package turns them into the state, the reward and, where it adds rules of its own, the end of
the episode. Changing a reward never requires opening the Godot project.

## Recording and videos

A headless Godot cannot render, so episodes are not filmed while they are played. Instead a
recording request passed to `reset()` makes the bridge store the position and rotation of
every body the environment declares, at every physics tick. When the episode ends, that replay
is handed to a second Godot process, kept off-screen, that plays it back in front of a camera
and writes a movie, which [FFmpeg](https://ffmpeg.org/) encodes to MP4 or GIF.

```python
state, info = env.reset(options={"recording": {"path": "episode.mp4"}})
...  # play the episode
video = env.wait_for_recording(info["recording"]["id"])  # info of the last step
```

Rendering happens in the background: the step that ends the episode returns at once with a
recording id, and training can go on while the video is made. The same replay can be filmed
from several cameras, and every view shows exactly the same episode, because physics is not
run again.

A request can set the output `path` (its extension chooses MP4, GIF or the raw replay as
JSON), the `camera` or `cameras` (names the environment defines), the `layout` for several
cameras (`grid`, `picture_in_picture`, `separate`), `size`, `fps`, a `caption`, an `overlay` of
the environment's telemetry, and pauses on the first and last frame (`initial_hold_seconds`,
`final_hold_seconds`). An environment may also offer a `director` layout, in which it chooses
the camera cuts itself.

## Seeds and reproducibility

`reset(seed=...)` seeds the environment's random generator, which decides the episode's
starting conditions. `reset()` without a seed draws one from the environment's own generator.

Two limits are worth knowing:

- **An episode can depend on the episodes before it.** The bridge adds no randomness of its
  own, so the same sequence of episodes in a fresh process can be replayed. Whether a single
  episode is also independent of the ones played before it in that process depends on how
  completely the environment's reset restores the physics; an environment's documentation says
  so when it does not.
- **Results are not identical across operating systems and CPUs.** Godot's builds for each
  system are compiled differently, and PyTorch picks its arithmetic routines for the CPU it
  finds, so the last digits of some results differ. A physics episode amplifies such
  differences, and the same seed can then end differently. Compare policies by their averages
  over many seeded episodes, not by single episodes, and measure them on the same machine.

## Failure handling

Actions are validated in Godot; a wrong shape or an out-of-range value raises
`rl_bridge.InvalidAction` in Python. Stepping before a reset or after the episode's end raises
`NotReset` or `EpisodeFinished`. If Godot stops answering, the call raises `TimeoutError`
after the environment's `timeout` (30 seconds by default).

Setting the environment variable `RL_GODOT_LOG_DIR` gives every Godot process its own log file
in that folder, which helps when many environments run at once.
