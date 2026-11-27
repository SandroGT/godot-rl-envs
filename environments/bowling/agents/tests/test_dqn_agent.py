import numpy as np
import pytest
import torch

from bowling_agents.dqn.agent import (
    ActionQuantizer,
    BranchingDQN,
    BranchingQNetwork,
    RepeatedExploration,
    commit_save,
    double_dqn_targets,
    load_last_save,
)
from bowling_agents.dqn.train import release_reward


def small_agent(**settings):
    return BranchingDQN(observations=207, seed=3, hidden_size=16, head_size=8, **settings)


def state(seed):
    return np.random.default_rng(seed).uniform(-1, 1, 207).astype(np.float32)


def test_quantizer_round_trip():
    quantizer = ActionQuantizer()
    indices = np.r_[np.arange(26) % 9, 1].astype(np.int64)
    action = quantizer.decode(indices)
    assert action.shape == (27,) and action[-1] == 1.0 and set(action[:26]) <= set(quantizer.levels)
    np.testing.assert_array_equal(quantizer.encode(action), indices)
    with pytest.raises(ValueError):
        quantizer.decode(np.full(27, 9))


def test_network_has_one_output_per_choice_in_every_branch():
    outputs = BranchingQNetwork(hidden=16, head=8)(torch.zeros(4, 207))
    assert [tuple(q.shape) for q in outputs] == [(4, 9)] * 26 + [(4, 2)]


def test_targets_keep_the_two_reward_columns_apart():
    torch.manual_seed(0)
    online, target = BranchingQNetwork(hidden=16, head=8), BranchingQNetwork(hidden=16, head=8)
    rewards = torch.tensor([[1.0, 5.0], [2.0, -1.0]])
    done = torch.tensor([True, False])
    targets = double_dqn_targets(online, target, torch.zeros(2, 207), rewards, done, 0.9)
    assert targets.shape == (2, 2)
    torch.testing.assert_close(targets[0], rewards[0])  # No bootstrap past a terminal state.
    assert not torch.allclose(targets[1], rewards[1])


def test_five_step_returns_are_stored_when_complete_and_at_the_episode_end():
    agent = small_agent(gamma=0.5, n_step=3)
    indices = np.zeros(27, np.int64)
    for step in range(4):
        agent.remember(state(step), indices, (1.0, 0.0), state(step + 1), done=False)
    assert len(agent.memory) == 2 and len(agent.pending) == 2
    agent.remember(state(4), indices, (1.0, 2.0), state(5), done=True)
    assert len(agent.memory) == 5 and not agent.pending and agent.episodes == 1
    first, last = agent.memory[0], agent.memory[-1]
    np.testing.assert_allclose(first[2], [1 + 0.5 + 0.25, 0.0])  # Three discounted rewards.
    assert first[4] is False and first[5] == np.float32(0.125)
    np.testing.assert_allclose(last[2], [1.0, 2.0])
    assert last[4] is True


def test_learning_changes_the_network_and_saving_restores_the_policy(tmp_path):
    agent = small_agent()
    indices = np.zeros(27, np.int64)
    for step in range(80):
        agent.remember(state(step), indices, (0.1, 0.0), state(step + 1), done=step % 10 == 9)
    before = [parameter.clone() for parameter in agent.online.parameters()]
    assert agent.learn(batch_size=32) is not None
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.online.parameters()))
    agent.save(tmp_path / "policy.pt", training_state=False)
    loaded = BranchingDQN.load(tmp_path / "policy.pt")
    np.testing.assert_array_equal(agent.act(state(0)), loaded.act(state(0)))
    action, _ = loaded.predict(state(0), deterministic=False)
    assert action.shape == (27,)


def test_training_state_survives_a_stop_and_a_damaged_save(tmp_path):
    agent = small_agent()
    indices = np.zeros(27, np.int64)

    def throw(start):
        for step in range(start, start + 10):
            agent.remember(state(step), indices, (0.1, 0.0), state(step + 1), done=step == start + 9)

    throw(0)
    commit_save(tmp_path, {"step": 10, "agent": agent.save_training(tmp_path, "10")})
    throw(10)
    agent.learn(batch_size=16)
    commit_save(tmp_path, {"step": 20, "agent": agent.save_training(tmp_path, "20")})

    resumed = small_agent()
    saved, failures = load_last_save(resumed, tmp_path)
    assert saved["step"] == 20 and not failures
    assert len(resumed.memory) == 20 and resumed.updates == 1
    np.testing.assert_array_equal(resumed.act(state(0)), agent.act(state(0)))
    assert resumed.rng.random() == agent.rng.random()

    (tmp_path / "state.json").write_text("")  # A save cut short by a power cut.
    fallback = small_agent()
    saved, failures = load_last_save(fallback, tmp_path)
    assert saved["step"] == 10 and len(failures) == 1 and len(fallback.memory) == 10


def test_repeated_exploration_repeats_a_random_action_within_an_episode():
    agent = small_agent()
    exploration = RepeatedExploration(np.random.default_rng(0), exponent=1.1, max_repeat=5)
    choices = [exploration.choose(agent, state(0), epsilon=1.0) for _ in range(40)]
    assert any(np.array_equal(a, b) for a, b in zip(choices, choices[1:]))
    exploration.reset()
    assert exploration.remaining == 0 and exploration.action is None
    greedy = exploration.choose(agent, state(0), epsilon=0.0)
    np.testing.assert_array_equal(greedy, agent.choose(state(0)))


def info(**changes):
    terms = dict.fromkeys(
        ("pins", "lane_progress", "release_speed", "lane_accuracy", "upright", "penalty"), 0.0
    )
    base = {"is_foul": False, "foul_reason": "", "release": {}, "reward_terms": terms}
    for key in list(changes):
        if key in terms:
            terms[key] = changes.pop(key)
    return base | changes


def test_the_release_branch_is_paid_for_pins_speed_over_the_lane_and_holding_upright():
    over_lane = {"position": [0.2, 0.3, 10.5]}
    beside_lane = {"position": [1.1, 0.3, 10.5]}
    assert release_reward(info(upright=0.004)) == 0.004
    assert release_reward(info(pins=7.0, release_speed=0.5, lane_progress=1.0, release=over_lane)) == 7.5
    assert release_reward(info(pins=0.0, release_speed=0.5, release=beside_lane)) == 0.0
    assert release_reward(info(is_foul=True, foul_reason="release_timeout", penalty=-1.0)) == -1.0
    assert release_reward(info(is_foul=True, foul_reason="fell", penalty=-1.0)) == 0.0
