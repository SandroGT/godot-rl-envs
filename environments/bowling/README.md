# Bowling

A physical bowler learns to throw a ball at ten pins. One episode is one throw.

![The bowling lane, with the bowler holding the ball](media/environment.png)

Inspired by b2studios' video
[AI Invents New Bowling Techniques](https://www.youtube.com/watch?v=EWjUY_3ubf4).

```python
from bowling_env import BowlingEnv

with BowlingEnv() as env:
    state, info = env.reset(seed=0)                                 # 207 numbers
    state, reward, terminated, truncated, info = env.step(action)   # 27 numbers in [-1, 1]
```

## The task

### One throw, one episode

1. **Get ready.** Ten pins stand at the end of the lane and the bowler holds the ball at rest on
   the approach. Its starting position varies a little from episode to episode.
2. **Move and swing.** At every decision the agent sees the scene and chooses how to move its
   body. A decision lasts 1/30 of a second, and the bowler has at most 60 of them, two seconds,
   to let go of the ball.
3. **Let it roll.** After the release there are no more decisions: the ball rolls and the pins
   fall on their own, and the episode ends when everything has settled.
4. **Count the pins.** The score is the number of pins knocked down, if the throw was legal.

A throw is a **foul**, and scores zero, when:

- a lower leg crosses the foul line, even in the air, or another body part touches the floor
  beyond it (a hand in the air may reach over the line), also while the ball is rolling;
- the ball is not released within the 60 decisions;
- the bowler falls while still holding the ball (its head drops below 1 m).

### The body

The bowler has **13 rigid body parts connected by 12 joints**, 87 kg in all, and stands on flat
soles. The ball starts attached to its right hand. A joint may rotate around several axes: a
shoulder has three controlled axes, an elbow one. Each controlled axis has its own motor,
**26 in total**. Nothing holds the body up: a big arm swing can throw it off balance.

| Joints | Joints | Controlled axes each | Motors |
|---|---|---|---|
| Spine and neck | 2 | 3 | 6 |
| Left and right shoulder | 2 | 3 | 6 |
| Left and right elbow | 2 | 1 | 2 |
| Left and right wrist | 2 | 2 | 4 |
| Left and right hip | 2 | 3 | 6 |
| Left and right knee | 2 | 1 | 2 |
| **Total** | **12** | | **26** |

![The twelve joints](media/joints.png)

### Actions

An action is **27 numbers between -1 and 1**.

- The first 26 are **target angles**, one per motor, scaled to that axis's range: -1 asks for
  its lower limit, +1 for its upper limit, and 0 is always 0 degrees. The motors have limited
  strength and speed, so reaching a target takes time, and gravity, inertia and contacts have
  their say. Holding a pose is an active choice too.
- The last one is the **release**: the bowler lets go of the ball when it is above 0.8. The
  ball leaves with the velocity of the moving hand, so its speed and direction come entirely
  from the bowler's movement.

### State

The state is a vector of **207 numbers between -1 and 1**.

| Measurements | Values | What they tell the agent |
|---|---|---|
| Position, linear velocity and angular velocity of each of the 13 body parts | 13 x 9 = 117 | Where the body is and how it is moving |
| Three relative angles at each of the 12 joints | 12 x 3 = 36 | How the joints are bent |
| Ball position, linear velocity and angular velocity | 9 | Where the ball is and how it is moving |
| One standing flag per pin | 10 | Which pins are still standing |
| Pelvis position, foul line, position of each pin | 3 + 1 + 30 = 34 | Where the bowler, the line and the pins are |
| Fraction of control time left | 1 | How long it can still wait before letting go |
| **Total** | **207** | |

The first 206 are measured in metres, metres per second and radians, and each is squashed
with `tanh(value / 5)` so that no input dominates because of its unit. The clock is already
between 0 and 1.

### Reward

The goal is legal pins. Early on a bowler misses every pin, so a legal throw is also paid for
useful steps on the way there.

| Term | Amount | When it is paid |
|---|---|---|
| Pins knocked down | 0 to 10 | With the release decision, if the throw is legal |
| Progress down the lane before leaving its sides | 0 to 1 | With the release decision, if the throw is legal |
| Release speed toward the head pin, capped at 8 m/s | 0 to 1 | With the release decision, if the throw is legal |
| Accuracy where the ball crosses the foul line, multiplied by lane progress | 0 to 1 | With the release decision, if the throw is legal |
| Upright posture while holding the ball | At most 0.25 over 60 decisions | A small amount at every decision |
| Foul | -1 | With the decision that ends the episode |

Everything about the throw is paid **together with the release decision**, while the swing
that made it possible happened many decisions earlier. A strike down the middle at full speed
is worth 13.

`info["reward_terms"]` gives each term of a step's reward, and
[gym/bowling_env/rewards.py](gym/bowling_env/rewards.py) is the whole definition. A policy can
earn some return while scoring zero pins, so judge bowlers by their pins, not their return.

## Trained bowlers

Two agents learn the task, and their checkpoints are in [checkpoints/](checkpoints/README.md).
Scores are over the same 100 test throws, with deterministic actions, measured on Windows 11.
On other systems the same throws can end a little differently (see the [checkpoints](checkpoints/README.md)).

| Bowler | Decisions trained | Mean pins | Throws that hit | Strikes | Fouls |
|---|---|---|---|---|---|
| **SAC** | 930,000 | 9.29 | 100% | 49% | 0% |
| **DQN** | 3,650,000 | 8.99 | 99% | 50% | 0% |
| SAC, mid-training | 500,000 | 2.86 | 42% | 9% | 1% |
| DQN, mid-training | 1,750,000 | 2.44 | 38% | 12% | 1% |

- **SAC** (Soft Actor-Critic) outputs the 27 continuous controls directly.
- **DQN** needs a discrete action set, so each motor chooses among nine target levels and the
  network has one output branch per control. It took more to make it bowl: about four times
  the decisions, a network four times larger and several additions. See
  [agents/](agents/README.md).

SAC is the natural method for this task. The DQN is included as a comparison: it shows what
a method built for discrete actions needs in order to bowl.

Clips of one throw each are in [media/](media/): `sac.mp4`, `dqn.mp4`, `sac-midway.mp4` and
`dqn-midway.mp4`, and before any training, `sac-untrained.mp4` and `dqn-untrained.mp4` (the
latter from an earlier version of the DQN, with five target levels instead of nine).

## Use it

From the repository root, after `uv sync` (see the [root README](../../README.md#quick-start)):

```bash
# Score a checkpoint on the 100 test throws
uv run python -m bowling_agents.evaluate environments/bowling/checkpoints/dqn.pt

# Film one throw (needs FFmpeg)
uv run python -m bowling_agents.evaluate environments/bowling/checkpoints/dqn.pt --record throw.mp4

# Train from scratch with the published settings
uv run python -m bowling_agents.sac.train --name my-sac
uv run python -m bowling_agents.dqn.train --name my-dqn
```

Load a checkpoint in Python:

```python
from bowling_agents.evaluation import load_policy
from bowling_env import BowlingEnv

policy = load_policy("environments/bowling/checkpoints/sac.zip")  # or dqn.pt
with BowlingEnv() as env:
    state, info = env.reset(seed=30_000_000)
    ended = False
    while not ended:
        action, _ = policy.predict(state, deterministic=True)
        state, reward, terminated, truncated, info = env.step(action)
        ended = terminated or truncated
    print("Pins:", 0 if info["is_foul"] else info["pins_down_this_throw"])
```

Film any episode by passing a recording request to `reset`:

```python
state, info = env.reset(seed=0, options={"recording": {"path": "throw.mp4", "layout": "director"}})
...  # play the episode
video = env.wait_for_recording(info["recording"]["id"])  # info of the last step
```

## Folder map

| Folder | Content |
|---|---|
| [simulation/](simulation/README.md) | The Godot project: lane, pins, ball, the bowler and its motors |
| [gym/](gym/) | `bowling_env`: `BowlingEnv`, the state encoding and the reward |
| [agents/](agents/README.md) | `bowling_agents`: the DQN and SAC training scripts, evaluation |
| [checkpoints/](checkpoints/README.md) | The four trained bowlers and how they were obtained |
| [media/](media/) | Pictures and clips |
| [docs/reference.md](docs/reference.md) | Joint ranges, the layout of the state, `info`, events, cameras, known limits |
