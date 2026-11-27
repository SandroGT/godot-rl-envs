# godot-rl-envs

Challenging reinforcement-learning environments built as physics simulations in
[Godot](https://godotengine.org/) and controlled from Python through the standard
[Gymnasium](https://gymnasium.farama.org/) interface.

Each environment comes with:

- the **simulation**, a Godot project that runs without a window and faster than real time;
- a **Python package** that exposes it as a Gymnasium environment;
- **example agents** with training and evaluation code;
- **checkpoints** of trained agents, with the settings and scores behind them.

The repository was created as supporting material for the course
[**Reinforcement and Adaptive Learning**](https://unica.coursecatalogue.cineca.it/corsi/2025/11198/insegnamenti/2026/23490/2025/1)
at the **University of Cagliari**.

> **Work in progress.** There is one environment so far, and interfaces may still change.

## Environments

| Environment | Task | Agents | Details |
|---|---|---|---|
| [Bowling](#bowling) | A 13-part physical body learns to throw a bowling ball at ten pins | Branching DQN, SAC | [README](environments/bowling/README.md) |

<a id="bowling"></a>

### Bowling (inspired by b2studios' video [AI Invents New Bowling Techniques](https://www.youtube.com/watch?v=EWjUY_3ubf4))

![The bowling lane, with the bowler holding the ball](environments/bowling/media/environment.png)

A bowler made of 13 rigid body parts and 12 joints holds a ball on the approach of a bowling
lane. At every decision the agent chooses a target angle for each of 26 joint axes and whether
to keep holding the ball or let it go. It has two seconds to swing and release; then the ball
rolls and the pins fall on their own. One episode is one throw at a full rack, and the goal is
to knock down as many pins as possible without stepping over the foul line.

The task is hard for three reasons: the action is continuous and high-dimensional, the body
must keep its own balance while it swings, and almost all of the reward arrives with a single
decision, the release, long after the movements that made a good throw possible. The
simulation runs about 12 times faster than real time.

The repository includes a branching DQN and a SAC agent that both learn to bowl, with their
checkpoints. SAC is the natural method for continuous control like this; the DQN is there on
purpose, as a comparison, to show what a method built for discrete actions needs in order to
solve the same task.

![One throw by the SAC bowler, left, and one by the DQN bowler, right](environments/bowling/media/sac-and-dqn.gif)

Left: **SAC - 930,000 decisions**. Right: **DQN - 3,650,000 decisions**. One throw each.

Everything about the environment is in its own folder:
[environments/bowling](environments/bowling/README.md).

## Quick start

You need Python 3.10 or newer, [uv](https://docs.astral.sh/uv/), and
[Godot 4](https://godotengine.org/download) (developed with 4.7). Filming throws also needs
[FFmpeg](https://ffmpeg.org/) on your `PATH`.

```bash
git clone https://github.com/SandroGT/godot-rl-envs.git
cd godot-rl-envs
uv sync
```

Python looks for Godot in the `GODOT` environment variable, then for `godot4` or `godot` on
your `PATH`. Set `GODOT` to the executable if it is elsewhere.

Watch a trained bowler score on the 100 test throws:

```bash
uv run python -m bowling_agents.evaluate environments/bowling/checkpoints/sac.zip
```

Or drive the environment yourself:

```python
from bowling_env import BowlingEnv

with BowlingEnv() as env:  # starts one Godot process
    state, info = env.reset(seed=0)
    ended = False
    while not ended:
        action = env.action_space.sample()  # 27 numbers in [-1, 1]
        state, reward, terminated, truncated, info = env.step(action)
        ended = terminated or truncated
```

The first time an environment starts, Godot imports the project, which takes a few seconds.

> :warning: **Platforms.** Everything here was developed, trained and measured on Windows 11. The
> environments also run on Linux (checked on Google Colab); macOS has not been tried. The
> physics engine and PyTorch compute slightly different numbers on different operating systems
> and CPUs, and an episode amplifies those differences, so the same seed can play out
> differently on another machine. Trained agents still work there, but their scores come out
> close to the published ones, not identical.

## How it works

- **Two processes.** Python starts a Godot process for each environment and talks to it over a
  local socket. Godot simulates the physics; Python holds the Gymnasium environment, the
  rewards and the agents.
- **The simulation waits for the agent.** Physics only advances when Python sends an action,
  so a slow policy never misses a step.
- **Faster than real time.** Training runs without a window or rendering, and Godot computes
  its fixed 60 Hz physics ticks as fast as the CPU allows.
- **Videos are made afterwards.** An episode can be recorded as the positions of every body at
  every tick, and rendered to a video from any camera once it is over, without simulating it
  again.
- **Seeds.** `reset(seed=...)` fixes an episode's starting conditions.

These hold for every environment; none of it is specific to one.

More in [docs/how-it-works.md](docs/how-it-works.md). To build a new environment on the same
bridge, see [docs/adding-an-environment.md](docs/adding-an-environment.md).

## Repository layout

```text
common/                    the bridge shared by every environment
  simulation-bridge/       Godot addon: connection, stepping, recording
  environment-bridge/      rl_bridge: launches Godot, Gymnasium base class, video rendering
docs/                      how the bridge works, how to add an environment
environments/
  bowling/
    README.md              the environment's page
    simulation/            Godot project
    gym/                   bowling_env: the Gymnasium environment and its rewards
    agents/                bowling_agents: DQN and SAC training, evaluation
    checkpoints/           trained agents and their metadata
    media/                 pictures and clips
    docs/                  reference details
```

Every environment follows the same structure.

## Development

```bash
uv run pytest        # tests; the ones that need Godot are skipped when it is not found
uv run ruff check .
uv run pyright
```

## License

[MIT](LICENSE).
