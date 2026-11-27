# The shared bridge

The code every environment builds on, in two halves. [How it works](../docs/how-it-works.md)
explains the design; [adding an environment](../docs/adding-an-environment.md) explains how to
use it.

## simulation-bridge/

The Godot addon, `addons/rl_bridge/rl_bridge.gd`. It connects to Python, pauses the scene
while it waits for an action, calls the environment scene's hooks, records the bodies an
environment declares when an episode is to be filmed, and plays recorded replays back for
rendering.

Godot resources must live inside a project, so each simulation carries a copy of the addon in
its own `addons/rl_bridge/`. This folder holds the original; keep the copies identical.

## environment-bridge/

The Python package `rl_bridge`:

- `GodotEnv`: a Gymnasium environment that finds and starts Godot, imports a project on its
  first launch, exchanges messages with the addon, queues the video of a recorded episode and
  shuts the process down.
- `render_replay`: turns a recorded replay into an MP4 or GIF with Godot and FFmpeg.
- The exceptions `InvalidAction`, `NotReset`, `EpisodeFinished` and `ProtocolError`.

It knows nothing about any particular environment.
