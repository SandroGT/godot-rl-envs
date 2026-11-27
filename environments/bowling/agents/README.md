# Bowling agents

`bowling_agents`: two example agents for the [bowling environment](../README.md), with the
code that trained the published [checkpoints](../checkpoints/README.md).

| Module | Content |
|---|---|
| [sac/train.py](bowling_agents/sac/train.py) | Train SAC |
| [dqn/train.py](bowling_agents/dqn/train.py) | Train the branching DQN |
| [dqn/agent.py](bowling_agents/dqn/agent.py) | The DQN itself: network, targets, replay, exploration |
| [evaluate.py](bowling_agents/evaluate.py) | Score a checkpoint on the test throws, or film a throw |
| [evaluation.py](bowling_agents/evaluation.py) | Throw outcomes, averages, validation and test seeds, checkpoint selection |
| [runs.py](bowling_agents/runs.py) | A training run's files: metrics, status, safe writes |

## Commands

Run from the repository root.

```bash
uv run python -m bowling_agents.sac.train --name my-sac     # about a million decisions
uv run python -m bowling_agents.dqn.train --name my-dqn     # four million decisions
uv run python -m bowling_agents.evaluate runs/sac/my-sac/best.zip
uv run python -m bowling_agents.evaluate runs/sac/my-sac/best.zip --record throw.mp4
```

Every script has `--help`. The defaults are the published settings; `--seed` and `--steps` are
the ones you will most likely change.

A run writes to `runs/<algorithm>/<name>/`:

| File | Content |
|---|---|
| `config.json`, `environment.json` | The arguments, and the simulation's description |
| `metrics.csv`, `history.jsonl` | One row per validation: decisions, seconds, validation and recent training averages |
| `validation-episodes.jsonl` | Every validation throw |
| `best.zip` / `best.pt` | The best checkpoint so far, by validation |
| `last.zip` / `last.pt`, `models/` | The latest policy, and every validated one |
| `status.json` | Updated every 1,000 decisions |
| `test.json` | The best checkpoint on the 100 test throws, when the run finishes |

Training takes hours, so both scripts can stop and resume: create an empty file named
`stop-request` in the run's folder to make it save and stop, and start it again with the same
arguments plus `--resume`. A run that crashed resumes from its last save the same way.

## Measuring a policy

Every 10,000 decisions a run plays 20 **validation** throws from fixed starting positions with
deterministic actions, and keeps the checkpoint with the highest mean of legal pins plus legal
lane progress. Lane progress tells early policies apart while they all score zero pins, and it
is why the best checkpoint can come before the end of training.

The 100 **test** throws are separate. They never update weights or choose a checkpoint.

## SAC

Soft Actor-Critic learns a stochastic policy that outputs the 27 controls directly, which
suits a continuous action space, together with two critics that estimate the return of a
state and action. The implementation is
[Stable-Baselines3](https://stable-baselines3.readthedocs.io/)'s; the script adds the
environment, validation and the run's files.

The entropy coefficient starts at 0.01 instead of the library's 1: with 27 controls, the usual
entropy bonus outweighs the small bowling rewards. All the settings are in the
[checkpoints](../checkpoints/README.md#sac).

## DQN

DQN chooses among a fixed set of actions, so the continuous controls have to be discretized,
and a plain DQN cannot do it: nine target levels for each of 26 motors, times hold or release,
is 2 x 9^26 actions. The agent in [dqn/agent.py](bowling_agents/dqn/agent.py) is a DQN with
these additions:

- **Branching.** The network has one output branch per control: 26 motor branches with nine
  target levels each, and one hold-or-release branch. The agent takes the best choice in every
  branch, and together they make the action. This is a factorized approximation of the full
  Q-function ([Tavakoli et al., 2018](https://arxiv.org/abs/1711.08946)).
- **Dueling.** Every branch adds an advantage per choice to a state value.
- **Double DQN.** The online network chooses the next action and the target network evaluates
  it, which reduces overestimation.
- **Split rewards.** The motor branches learn from the environment's reward. The release
  branch learns from its own: pins, the release speed of a throw let go within the lane's
  width, the upright bonus, and -1 for never letting go. With a single reward, the shaping,
  mostly the release-speed bonus, made letting go at once worth a little, and the bowler never
  held the ball long enough to try a swing. The release branch has its own value head and its
  own bootstrap target ([van Seijen et al., 2017](https://arxiv.org/abs/1706.04208)).
- **5-step returns.** A stored transition sums the rewards of five decisions before
  bootstrapping, so the pins paid at the end of a throw reach the swing's decisions sooner.
- **Repeated exploration.** A random action is repeated for a random number of decisions
  ([Dabney et al., 2021](https://arxiv.org/abs/2006.01782)). A single random decision only
  nudges the joints for 1/30 of a second; a repeated one makes a movement.
- **A rare random release.** A random action lets go of the ball with probability 0.136
  instead of one half, which would end most exploring throws within two decisions.
- **A long, slow schedule.** Epsilon falls over 1.4 million decisions, the replay memory holds
  a million transitions, and the network is wider than SAC's.

Even so the DQN needs about four times as many decisions as SAC to reach a similar score, and
with these settings it scores close to zero for its first million.

## Tests

```bash
uv run pytest environments/bowling
```
