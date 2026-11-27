"""Branching dueling Double DQN for the bowler's 27 controls.

A single Q-value per complete action is out of reach: nine target levels for each of 26 joint
axes, times hold or release, is 2 x 9^26 actions. Instead the network has one **branch** per
control (Tavakoli et al., 2018, "Action Branching Architectures"): 26 motor branches that each
choose one of nine target levels (-1 to 1 in steps of 0.25) and one branch that chooses to hold
or release the ball. The agent picks the best choice in every branch, and the 27 choices
together make the action. Each branch is dueling: a state value plus one advantage per choice.

**Split rewards** (reward decomposition, as in van Seijen et al., 2017, "Hybrid Reward
Architecture"). The motor branches learn from the environment's full reward. The release
branch learns from its own reward (see ``train.release_reward``) with its own value head and
its own bootstrap target, so the shaping that pays the motors for a good swing cannot make
letting go at once look good to the release branch.

**Multi-step returns.** Each stored transition sums the discounted rewards of up to ``n_step``
decisions (both reward columns) and bootstraps from the state reached after them, so pins paid
at the end of a throw reach the decisions of the swing in fewer updates.

**Double DQN** targets: the online network chooses the next action in every branch and the
target network evaluates it.
"""

from __future__ import annotations

import json
import os
from collections import deque
from copy import deepcopy
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn

ALGORITHM = "branching_dueling_double_dqn"


class ActionQuantizer:
    """Branch choices to an action: nine levels per motor target, then hold (0) or release (1)."""

    levels = np.linspace(-1, 1, 9).astype(np.float32)
    sizes = (9,) * 26 + (2,)

    def decode(self, indices):
        indices = np.asarray(indices)
        if indices.shape != (27,) or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Expected 27 integer branch choices.")
        if np.any(indices < 0) or np.any(indices >= np.asarray(self.sizes)):
            raise ValueError("Branch choice is out of range.")
        return np.concatenate(
            (self.levels[indices[:26]], [-1.0 if indices[-1] == 0 else 1.0])
        ).astype(np.float32)

    def encode(self, action):
        action = np.asarray(action)
        if action.shape != (27,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("Expected 27 finite controls in [-1, 1].")
        motors = np.abs(action[:26, None] - self.levels).argmin(1)
        return np.concatenate((motors, [int(action[-1] > 0)])).astype(np.int64)


class BranchingQNetwork(nn.Module):
    """Two shared layers, then per branch: a value head plus an advantage head (dueling)."""

    def __init__(self, observations=207, sizes=ActionQuantizer.sizes, hidden=256, head=64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(observations, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.value = nn.Sequential(nn.Linear(hidden, head), nn.ReLU(), nn.Linear(head, 1))
        self.release_value = nn.Sequential(nn.Linear(hidden, head), nn.ReLU(), nn.Linear(head, 1))
        self.advantages = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, head), nn.ReLU(), nn.Linear(head, size))
            for size in sizes
        )

    def forward(self, states):
        shared = self.shared(states)
        advantages = [head(shared) for head in self.advantages]
        # The motor branches share one value; the release branch (the last one) estimates a
        # different return, so it has its own.
        values = [self.value(shared)] * (len(advantages) - 1) + [self.release_value(shared)]
        return [v + a - a.mean(-1, keepdim=True) for v, a in zip(values, advantages)]


def double_dqn_targets(online, target, next_states, rewards, done, gamma):
    """Two targets per transition: column 0 for the motor branches, column 1 for the release.

    ``rewards`` has the same two columns. The motors bootstrap from the mean of the motor
    branches' values, the release branch from its own.
    """
    with torch.no_grad():
        choices = [values.argmax(1, keepdim=True) for values in online(next_states)]
        values = [q.gather(1, choice).squeeze(1) for q, choice in zip(target(next_states), choices)]
        values = torch.stack(values, dim=1)
        bootstrap = torch.stack((values[:, :-1].mean(1), values[:, -1]), dim=1)
        return rewards + gamma * torch.where(done[:, None], 0.0, bootstrap)


class RepeatedExploration:
    """Temporally-extended epsilon-greedy ("ez-greedy", Dabney, Ostrovski & Barreto, 2021).

    With probability epsilon, pick a random action and repeat it for a random number of
    decisions drawn from a zeta distribution (capped). One random decision only nudges the
    joint targets for 1/30 s; a repeated one holds them long enough for the joints to move.
    Call ``reset`` at every episode start so a repeat never crosses episodes.
    """

    def __init__(self, rng, exponent=2.0, max_repeat=30):
        if exponent <= 1 or max_repeat < 1:
            raise ValueError("Need a zeta exponent above 1 and a positive repeat cap.")
        self.rng, self.exponent, self.max_repeat = rng, exponent, max_repeat
        self.remaining, self.action = 0, None

    def reset(self):
        self.remaining, self.action = 0, None

    def choose(self, agent, observation, epsilon, release_probability=None):
        if self.remaining > 0 and self.action is not None:
            self.remaining -= 1
            return self.action.copy()
        if self.rng.random() < epsilon:
            self.action = agent.choose(observation, 1.0, release_probability)
            duration = min(int(self.rng.zipf(self.exponent)), self.max_repeat)
            self.remaining = duration - 1
            return self.action.copy()
        return agent.choose(observation)


class BranchingDQN:
    def __init__(
        self,
        observations=207,
        seed=0,
        device="cpu",
        capacity=1_000_000,
        lr=3e-4,
        gamma=0.999,
        target_interval=250,
        n_step=5,
        hidden_size=256,
        head_size=64,
        explore_release=0.136,
    ):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)
        self.observations = int(observations)
        self.quantizer = ActionQuantizer()
        self.hidden_size, self.head_size = int(hidden_size), int(head_size)
        self.online = BranchingQNetwork(
            self.observations, hidden=self.hidden_size, head=self.head_size
        ).to(self.device)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.memory = deque(maxlen=capacity)
        # For saving the memory in pieces: transitions ever stored, how many of them are saved,
        # and the saved pieces [file, transitions] that still reach into the memory's window.
        self.stored, self.saved, self.pieces = 0, 0, []
        self.episodes = 0
        self.n_step, self.pending = n_step, deque()
        self.gamma, self.lr = gamma, lr
        self.target_interval = target_interval
        self.explore_release = explore_release
        self.updates = 0

    def choose(self, observation, epsilon=0.0, release_probability=None):
        """The greedy choice in every branch or, with probability epsilon, a random one.

        ``release_probability`` sets how often a random choice lets go of the ball; by
        default the release branch is uniform like every other branch (one half).
        """
        if self.rng.random() < epsilon:
            indices = np.array(
                [self.rng.integers(size) for size in self.quantizer.sizes], dtype=np.int64
            )
            if release_probability is not None:
                indices[-1] = int(self.rng.random() < release_probability)
            return indices
        with torch.no_grad():
            state = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
            return np.array([q.argmax().item() for q in self.online(state)], dtype=np.int64)

    def act(self, observation):
        """The greedy action for a state."""
        return self.quantizer.decode(self.choose(observation))

    def predict(self, observation, deterministic=True):
        """The interface Stable-Baselines3 models offer: ``(action, None)``.

        ``deterministic=False`` acts like the very start of training (epsilon = 1): every
        branch random, the release branch letting go with ``explore_release``.
        """
        if deterministic:
            return self.act(observation), None
        return self.quantizer.decode(self.choose(observation, 1.0, self.explore_release)), None

    def remember(self, obs, indices, reward, next_obs, done, episode_end=None):
        """``reward`` is a pair: (the motors' reward, the release branch's reward).

        ``episode_end`` says whether the episode stops here (default: ``done``); pass it when
        an episode can also stop at a time limit, which is not a terminal state.
        Decisions wait in ``pending`` until ``n_step`` of them complete a stored transition;
        the episode's end stores the rest.
        """
        self.quantizer.decode(indices)  # Validate before inserting into replay.
        motor_reward, release_reward = reward
        self.pending.append(
            (
                np.array(obs, dtype=np.float32, copy=True),
                np.array(indices, copy=True),
                np.array([motor_reward, release_reward], dtype=np.float32),
                np.array(next_obs, dtype=np.float32, copy=True),
                bool(done),
            )
        )
        if done if episode_end is None else episode_end:
            while self.pending:
                self._store_oldest()
            self.episodes += 1
        elif len(self.pending) == self.n_step:
            self._store_oldest()

    def _store_oldest(self):
        total, discount = np.zeros(2, dtype=np.float32), 1.0
        for _, _, reward, next_obs, done in self.pending:
            total += discount * reward
            discount *= self.gamma
            if done:
                break
        obs, indices = self.pending[0][:2]
        self.memory.append((obs, indices, total, next_obs, done, np.float32(discount)))
        self.stored += 1
        self.pending.popleft()

    def learn(self, batch_size=64):
        if len(self.memory) < batch_size:
            return None
        indices = self.rng.choice(len(self.memory), batch_size, replace=False)
        columns = zip(*[self.memory[int(i)] for i in indices])
        states, actions, rewards, next_states, done, discounts = [
            torch.as_tensor(np.asarray(column), device=self.device) for column in columns
        ]
        targets = double_dqn_targets(
            self.online, self.target, next_states.float(), rewards.float(), done.bool(),
            discounts.float()[:, None],
        )
        predicted = torch.stack(
            [
                q.gather(1, actions[:, i : i + 1].long()).squeeze(1)
                for i, q in enumerate(self.online(states.float()))
            ],
            dim=1,
        )
        motors = predicted.shape[1] - 1
        targets = torch.cat((targets[:, :1].expand(-1, motors), targets[:, 1:]), dim=1)
        loss = nn.functional.smooth_l1_loss(predicted, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path, training_state=True):
        """Save the agent. ``training_state=False`` keeps only the online network (a quarter
        of the size): enough to act and evaluate, while further training restarts the target
        network from it and the optimizer from scratch."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = dict(
            algorithm=ALGORITHM,
            observations=self.observations,
            hidden_size=self.hidden_size,
            head_size=self.head_size,
            levels=self.quantizer.levels.tolist(),
            sizes=list(self.quantizer.sizes),
            online=self.online.state_dict(),
            gamma=self.gamma,
            lr=self.lr,
            target_interval=self.target_interval,
            n_step=self.n_step,
            updates=self.updates,
        )
        if training_state:
            data.update(target=self.target.state_dict(), optimizer=self.optimizer.state_dict())
        torch.save(data, path)

    @classmethod
    def load(cls, path, device="cpu"):
        data = torch.load(path, map_location=device, weights_only=True)
        if data.get("algorithm") != ALGORITHM:
            raise ValueError("Not a branching DQN checkpoint.")
        if data["levels"] != ActionQuantizer.levels.tolist() or data["sizes"] != list(
            ActionQuantizer.sizes
        ):
            raise ValueError("Checkpoint uses a different action quantization.")
        agent = cls(
            observations=data["observations"],
            device=device,
            gamma=data["gamma"],
            lr=data["lr"],
            target_interval=data["target_interval"],
            n_step=data["n_step"],
            hidden_size=data["hidden_size"],
            head_size=data["head_size"],
        )
        agent.online.load_state_dict(data["online"])
        agent.target.load_state_dict(data.get("target", data["online"]))
        if "optimizer" in data:
            agent.optimizer.load_state_dict(data["optimizer"])
        agent.updates = data["updates"]
        return agent

    # --- Stop and resume: the training state, saved between two episodes ------------------

    MEMORY_COLUMNS = ("obs", "indices", "rewards", "next_obs", "done", "discount")

    def _rows(self, arrays):
        for obs, indices, rewards, next_obs, done, discount in zip(*arrays):
            yield (np.array(obs), np.array(indices), np.array(rewards), np.array(next_obs),
                   bool(done), np.float32(discount))

    def save_training(self, folder, tag):
        """Write what further training needs into ``folder``, incrementally: the networks and
        optimizer as ``agent-<tag>.pt`` and only the transitions stored since the last call as
        ``memory-<tag>.npz`` (a piece of the replay memory; the pieces together hold at least
        the whole memory, older ones are dropped from the list). Only between episodes:
        decisions still waiting for their n-step return would be lost. Returns the state to
        keep with it (``commit_save`` writes it and removes the files no kept state names).
        """
        if self.pending:
            raise RuntimeError("Save training between episodes, not inside one.")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        pending = folder / f"agent-{tag}.pending.pt"
        self.save(pending)
        to_disk(pending)
        pending.replace(folder / f"agent-{tag}.pt")
        new = min(self.stored - self.saved, len(self.memory))
        if new:
            rows = list(islice(reversed(self.memory), new))[::-1]
            name = f"memory-{tag}.npz"
            pending = folder / f"memory-{tag}.pending.npz"
            arrays = [np.asarray(values) for values in zip(*rows)]
            with pending.open("wb") as stream:
                np.savez(stream, **dict(zip(self.MEMORY_COLUMNS, arrays)))  # type: ignore[arg-type]
            to_disk(pending)
            pending.replace(folder / name)
            self.pieces = [piece for piece in self.pieces if piece[0] != name] + [[name, new]]
            self.saved = self.stored
        total = sum(rows for _, rows in self.pieces)
        while len(self.pieces) > 1 and total - self.pieces[0][1] >= self.memory.maxlen:
            total -= self.pieces.pop(0)[1]  # Wholly older than the memory's window.
        return {
            "agent": f"agent-{tag}.pt",
            "pieces": [list(piece) for piece in self.pieces],
            "transitions": len(self.memory),
            "stored": self.stored,
            "episodes": self.episodes,
            "updates": self.updates,
            "rng": self.rng.bit_generator.state,
        }

    @staticmethod
    def clean_training(folder, *states):
        """Remove agent and memory files none of the saved states names: older networks,
        pieces that left the memory's window, and leftovers of an interrupted save."""
        keep = set()
        for state in states:
            keep.update({state.get("agent"), *(name for name, _ in state.get("pieces", []))})
        for path in Path(folder).iterdir():
            if path.name.startswith(("agent", "memory-")) and path.name not in keep:
                path.unlink()

    def load_training(self, folder, state):
        """Restore what ``save_training`` wrote into an agent built with the same settings."""
        folder = Path(folder)
        data = torch.load(folder / state["agent"], map_location=self.device, weights_only=True)
        self.online.load_state_dict(data["online"])
        self.target.load_state_dict(data["target"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.updates = data["updates"]
        self.memory.clear()
        for name, rows in state["pieces"]:
            with np.load(folder / name) as piece:
                arrays = [piece[column] for column in self.MEMORY_COLUMNS]
            if len(arrays[0]) != rows:
                raise ValueError(f"{name} holds {len(arrays[0])} transitions, not {rows}.")
            self.memory.extend(self._rows(arrays))
        self.pieces = [list(piece) for piece in state["pieces"]]
        self.stored = self.saved = state["stored"]
        if len(self.memory) != state["transitions"] or self.updates != state["updates"]:
            raise ValueError("The saved training state is incomplete.")
        self.episodes = state["episodes"]
        self.rng.bit_generator.state = state["rng"]
        self.pending.clear()


# A save is a state file naming an agent file and the memory pieces that belong together. Two
# are kept: STATE (the last one) and PREVIOUS (the one before). A power cut during a save can
# leave new files empty, so every file is forced onto the disk before it gets its name, and the
# save before stays whole until the next one is complete.
STATE, PREVIOUS = "state.json", "state.previous.json"


def to_disk(path):
    """Force a written file onto the disk (after a power cut, a file that is not can be empty)."""
    with open(path, "rb+") as stream:
        os.fsync(stream.fileno())


def read_state(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # Missing, or not JSON (empty after a power cut).
        return None


def commit_save(folder, state):
    """Make ``state`` (whose "agent" entry comes from ``save_training``) the last save in
    ``folder``: the last one so far becomes the previous one, and files neither names are
    removed."""
    folder = Path(folder)
    pending = folder / (STATE + ".pending")
    with pending.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(state, default=lambda value: value.item()))
        stream.flush()
        os.fsync(stream.fileno())
    current, previous = folder / STATE, folder / PREVIOUS
    if read_state(current) is not None:
        current.replace(previous)
    pending.replace(current)
    kept = [saved["agent"] for saved in (state, read_state(previous)) if saved is not None]
    BranchingDQN.clean_training(folder, *kept)


def load_last_save(agent, folder):
    """Load the last save in ``folder`` that reads completely into ``agent``: STATE, or
    PREVIOUS when STATE or one of its files is missing or damaged. Returns the state and what
    was wrong with a save that was passed over (it is set aside as ``<name>.damaged``)."""
    folder, failures = Path(folder), []
    for name in (STATE, PREVIOUS):
        path, saved = folder / name, read_state(folder / name)
        try:
            if saved is None:
                raise ValueError("missing or unreadable")
            agent.load_training(folder, saved["agent"])
        except Exception as error:  # Whatever a file cut short raises in json, zipfile or torch.
            failures.append(f"{name}: {error!r}"[:300])
            if path.exists():
                path.replace(folder / (name + ".damaged"))
            continue
        if name == PREVIOUS:
            path.replace(folder / STATE)
        other = read_state(folder / PREVIOUS)
        kept = [saved["agent"]] + ([other["agent"]] if other is not None else [])
        agent.clean_training(folder, *kept)  # Leftovers of an interrupted save.
        return saved, failures
    raise RuntimeError(f"No complete save in {folder}: {failures}")
