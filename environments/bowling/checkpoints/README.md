# Bowling checkpoints

Four trained bowlers: the final policy of one SAC run and of one DQN run, and one earlier
snapshot of each, to show a policy part-way through learning.

| File | Bowler | Decisions | Episodes | Training time | Mean pins | Strikes | Fouls |
|---|---|---|---|---|---|---|---|
| `sac.zip` | SAC | 930,000 | 79,458 | about 5 hours | 9.29 | 49% | 0% |
| `dqn.pt` | DQN | 3,650,000 | about 342,000 | about 28 hours | 8.99 | 50% | 0% |
| `sac-midway.zip` | SAC, mid-training | 500,000 | 32,414 | about 2.5 hours | 2.86 | 9% | 1% |
| `dqn-midway.pt` | DQN, mid-training | 1,750,000 | about 136,000 | about 12 hours | 2.44 | 12% | 1% |

[checkpoints.json](checkpoints.json) holds the same information and more for every file:
network, all hyperparameters, selection rule, the full test results and the training command.

## How they were obtained

- **Same task.** Both learners trained on the environment exactly as it is in this
  repository, starting from untrained networks and learning only from their own exploration.
- **One run each.** `sac.zip` and `sac-midway.zip` come from the same run (seed 4), `dqn.pt`
  and `dqn-midway.pt` from the same run (seed 1). Results vary between seeds: of five SAC seeds
  trained for a million decisions, four learned to bowl; all three DQN seeds trained this way
  learned to bowl, the other two reaching 6.5 and 6.0 pins.
- **Selection.** Each run was validated every 10,000 decisions on 20 fixed throws and kept the
  checkpoint with the highest mean of legal pins plus legal lane progress (ties broken by the
  mean return). `sac.zip` and `dqn.pt` are those checkpoints. The mid-training files are the
  policies saved at 500,000 and 1,750,000 decisions.
- **Test.** Scores are over 100 fixed throws (seeds 30,000,000 to 30,000,099) that were never
  used for training or selection, played in order in a fresh environment, with deterministic
  actions.
- **Platform.** Training and test ran on Windows 11, where the test repeats exactly. On Linux
  the bowlers bowl too, but some throws end differently, because the physics and the networks
  compute slightly different numbers there. On Google Colab, the first 10 test throws gave SAC
  8.7 pins and DQN 8.8, against 9.5 and 9.4 on Windows, with 3 and 4 of the 10 throws
  identical. Ten throws are too few to tell whether the averages really differ.
- **Time.** Wall-clock time including the validations, on an AMD Ryzen 7 9800X3D with one CPU
  thread per run while several runs shared the CPU. A run alone is roughly 1.5 to 2 times
  faster. The DQN's episode counts are estimates, within 1%.
- **Interruptions.** The SAC run was trained to 300,000 decisions and then continued from its
  saved state. The DQN run was resumed three times, once after a power cut.

## SAC

Soft Actor-Critic, [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)'s
implementation.

| | |
|---|---|
| Actor | 207 → 128 → 128 (ReLU) → mean and log standard deviation of the 27 controls, squashed with tanh |
| Critics | Two Q-networks, each (207 + 27) → 128 → 128 (ReLU) → 1, with target copies |
| Parameters | 143,544 (actor 50,102, two critics 93,442) |
| Learning rate | 3e-4, Adam |
| Discount | 0.999 |
| Replay memory | 100,000 transitions |
| Batch size | 64 |
| Before learning | 1,000 decisions with random actions |
| Updates | One per decision; target critics follow with tau = 0.005 |
| Entropy coefficient | Learned, starting at 0.01; target entropy -27 |

```bash
uv run python -m bowling_agents.sac.train --name sac
```

## DQN

Branching dueling Double DQN with split rewards, 5-step returns and repeated exploration. What
each of these is and why it is there: [agents/README.md](../agents/README.md).

| | |
|---|---|
| Shared layers | 207 → 256 → 256 (ReLU) |
| Branches | 27: one per motor with 9 target levels (-1 to 1 in steps of 0.25), one for hold or release |
| Heads | Per branch, an advantage head 256 → 64 → choices; one value head 256 → 64 → 1 for the motor branches and one for the release branch |
| Parameters | 611,502 (shared layers 119,040, heads 492,462) |
| Learning rate | 3e-4, Adam; Huber loss; gradient norm clipped at 10 |
| Discount | 0.999 |
| Returns | 5-step |
| Replay memory | 1,000,000 transitions |
| Batch size | 64 |
| Before learning | 1,000 decisions |
| Updates | One per decision; the target network is copied every 250 updates |
| Epsilon | From 1.0 to 0.05, linearly over the first 1,400,000 decisions |
| Exploration | A random action is repeated for a random number of decisions (zeta distribution, exponent 2, at most 30); a random action lets go of the ball with probability 0.136 |
| Rewards | Motor branches: the environment's reward. Release branch: pins, release speed for throws let go within the lane's width, the upright bonus, and -1 for never letting go |

```bash
uv run python -m bowling_agents.dqn.train --name dqn
```

`dqn.pt` and `dqn-midway.pt` hold the network's weights only (no optimizer state or target
network), which is all that acting needs.

## Loading

```python
from bowling_agents.evaluation import load_policy

policy = load_policy("environments/bowling/checkpoints/dqn.pt")   # or a .zip for SAC
action, _ = policy.predict(state, deterministic=True)
```

A SAC file is a Stable-Baselines3 model (`SAC.load`); a DQN file loads with
`bowling_agents.dqn.agent.BranchingDQN.load`.
