"""Train the branching DQN on the bowling environment.

    python -m bowling_agents.dqn.train --name my-dqn

The defaults are the settings of the published ``dqn`` checkpoint. Training is slow to start:
with these settings the first pins fall after more than a million decisions, and the published
bowler was chosen at 3.65 million (about 30 hours with several runs sharing one CPU).

**Stop and resume.** After every validation the run saves what training needs (networks,
optimizer, counters, random states and the new part of the replay memory) into its ``resume``
folder. An empty file named ``stop-request`` in the run's folder asks it to save and stop at
the next episode start. ``--resume`` with the original arguments continues from the last save
with a new episode, after a stop, a crash or a power cut.

A Godot process that stops answering or crashes is replaced and training carries on; every
replacement is logged to ``godot-restarts.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from bowling_env import BowlingEnv
from bowling_env.rewards import released_over_lane
from rl_bridge.errors import ProtocolError

from ..evaluation import (
    TEST_SEEDS,
    VALIDATION_SEEDS,
    TrainingThrows,
    checkpoint_score,
    evaluate,
    summarize,
)
from ..runs import (
    STOP_REQUEST,
    atomic_json,
    recover_metrics,
    run_lock,
    write_metrics,
    write_status,
)
from .agent import PREVIOUS, STATE, BranchingDQN, RepeatedExploration, commit_save, load_last_save

RESUME_FOLDER = "resume"
BRIDGE_FAILURES = (TimeoutError, ConnectionError, ProtocolError)
MAX_GODOT_RESTARTS = 50


def release_reward(info):
    """What the release branch learns from: pins, the release speed of a throw let go within
    the lane's width, the upright bonus while it holds the ball, and -1 for never letting go.

    Lane progress and accuracy are left to the motors. Paid to the release branch, they made
    letting go at once worth a little, and it never held the ball long enough to try a swing.
    A fall or a step over the foul line costs it nothing: those are the body's doing.
    """
    if info["is_foul"]:
        return -1.0 if info["foul_reason"] == "release_timeout" else 0.0
    terms = info["reward_terms"]
    speed = terms["release_speed"] if released_over_lane(info) else 0.0
    return terms["pins"] + speed + terms["upright"]


def epsilon_at(step, args):
    """Linear decay from --epsilon-start to --epsilon-end over --epsilon-decay-steps."""
    fraction = min(1.0, step / args.epsilon_decay_steps)
    return args.epsilon_start + fraction * (args.epsilon_end - args.epsilon_start)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="The run's folder under --output-root.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4_000_000, help="Training decisions.")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--hidden-size", type=int, default=256, help="Width of the two shared layers.")
    parser.add_argument("--head-size", type=int, default=64, help="Width of each value and advantage head.")
    parser.add_argument("--memory-size", type=int, default=1_000_000, help="Replay memory, in transitions.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-step", type=int, default=5, help="Decisions summed per stored transition.")
    parser.add_argument("--target-interval", type=int, default=250, help="Updates between target network copies.")
    parser.add_argument("--warmup", type=int, default=1_000, help="Decisions before learning starts.")
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=int, default=1_400_000)
    parser.add_argument(
        "--explore-release",
        type=float,
        default=0.136,
        help="Chance that a random choice lets go of the ball. A uniform choice (0.5) would end "
        "most exploring throws within two decisions; 0.136 is how often SAC's untrained policy "
        "lets go.",
    )
    parser.add_argument(
        "--explore-repeat",
        type=float,
        default=2.0,
        help="Exponent of the zeta distribution of how long a random action is repeated.",
    )
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--heartbeat-every", type=int, default=1_000)
    parser.add_argument("--output-root", type=Path, default=Path("runs/dqn"))
    parser.add_argument("--godot-path")
    parser.add_argument("--resume", action="store_true", help="Continue the run from its last save.")
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.heartbeat_every, args.epsilon_decay_steps) <= 0:
        parser.error("Budgets and intervals must be positive.")
    if not 0 <= args.epsilon_end <= args.epsilon_start <= 1:
        parser.error("Epsilon must fall within [0, 1].")
    if not 0 < args.explore_release < 1 or args.explore_repeat <= 1:
        parser.error("--explore-release must be in (0, 1) and --explore-repeat above 1.")
    return parser, args


def main():
    parser, args = parse_arguments()
    output = args.output_root / args.name
    config = json.loads(json.dumps(vars(args), default=str))
    if args.resume:
        if not any((output / RESUME_FOLDER / name).exists() for name in (STATE, PREVIOUS)):
            parser.error(f"No saved training state in {output / RESUME_FOLDER}.")
        # The same experiment only: a changed argument would silently continue a different run.
        saved = json.loads((output / "config.json").read_text())
        changed = {
            key: (saved.get(key), value)
            for key, value in config.items()
            if key != "resume" and saved.get(key) != value
        }
        if changed:
            parser.error(f"Arguments differ from the original launch (saved, now): {changed}")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with run_lock(output):
        if not args.resume:
            atomic_json(output / "config.json", config)
        train(args, output)


def train(args, output):
    import torch

    torch.set_num_threads(1)
    started = time.perf_counter()
    step, epsilon, best = 0, args.epsilon_start, (-1.0, float("-inf"))
    train_env = validation_env = None
    restarts = []

    def status(state, **extra):
        write_status(
            output / "status.json",
            {
                "status": state,
                "pid": os.getpid(),
                "step": step,
                "target_steps": args.steps,
                "epsilon": round(epsilon, 4),
                "seconds": round(time.perf_counter() - started, 2),
                "updated_unix": time.time(),
                **extra,
            },
        )

    def replace_godot(broken, where, error):
        """Log the failure, close the broken Godot and return a fresh environment."""
        record = {
            "step": step,
            "where": where,
            "error": f"{type(error).__name__}: {error}",
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.perf_counter() - started, 2),
        }
        restarts.append(record)
        with (output / "godot-restarts.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        print(json.dumps({"godot_restart": record}), flush=True)
        if len(restarts) > MAX_GODOT_RESTARTS:
            raise RuntimeError(f"Godot failed {len(restarts)} times; stopping.") from error
        try:
            broken.close()
        except Exception:  # A stalled Godot may not answer the close request either.
            pass
        return BowlingEnv(godot_path=args.godot_path)

    def reset_training():
        assert train_env is not None
        while True:
            try:
                return train_env.reset()
            except BRIDGE_FAILURES as error:
                train_env.env = replace_godot(train_env.env, "train reset", error)

    def evaluate_with_restarts(policy, seeds):
        nonlocal validation_env
        while True:
            try:
                return evaluate(policy, validation_env, seeds)
            except BRIDGE_FAILURES as error:
                validation_env = replace_godot(validation_env, "validation", error)

    try:
        status("starting")
        simulation = BowlingEnv(godot_path=args.godot_path)
        train_env = TrainingThrows(simulation, args.seed)
        validation_env = BowlingEnv(godot_path=args.godot_path)
        atomic_json(output / "environment.json", simulation.description)
        agent = BranchingDQN(
            seed=args.seed,
            capacity=args.memory_size,
            lr=args.learning_rate,
            gamma=args.gamma,
            target_interval=args.target_interval,
            n_step=args.n_step,
            hidden_size=args.hidden_size,
            head_size=args.head_size,
            explore_release=args.explore_release,
        )
        exploration = RepeatedExploration(np.random.default_rng(args.seed + 1), args.explore_repeat)
        losses = []
        stop_request, resume_folder = output / STOP_REQUEST, output / RESUME_FOLDER
        stop_request.unlink(missing_ok=True)  # A request left from an earlier stop is not a new one.

        def save_resume():
            """Everything needed to continue from here, written between two episodes."""
            resume_folder.mkdir(exist_ok=True)
            state = {
                "step": step,
                "seconds": round(time.perf_counter() - started, 2),
                "best": list(best),
                "losses": losses,
                "restarts": restarts,
                "agent": agent.save_training(resume_folder, f"{step:09d}"),
                "training_starts_rng": train_env.rng.bit_generator.state,
                "recent": list(train_env.recent),
                "all_episodes": train_env.all_episodes,
                "exploration_rng": exploration.rng.bit_generator.state,
                "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            commit_save(resume_folder, state)

        # Saved after every validation (at the next episode start), so a crash costs at most
        # --eval-every decisions, and on a stop request.
        save_due = False

        if args.resume:
            saved, failures = load_last_save(agent, resume_folder)
            for failure in failures:  # The last save was damaged: continuing from the one before.
                print(json.dumps({"damaged_save": failure}), flush=True)
            step, best, losses = saved["step"], tuple(saved["best"]), saved["losses"]
            restarts.extend(saved["restarts"])
            started = time.perf_counter() - saved["seconds"]  # "seconds" counts training time.
            train_env.rng.bit_generator.state = saved["training_starts_rng"]
            train_env.recent.extend(saved["recent"])
            train_env.all_episodes = saved["all_episodes"]
            exploration.rng.bit_generator.state = saved["exploration_rng"]
            # Rows written after the save (a crash after it) would repeat: set them aside.
            recover_metrics(output, step)
            with (output / "resumes.jsonl").open("a") as log:
                resumed = time.strftime("%Y-%m-%d %H:%M:%S")
                log.write(json.dumps({"step": step, "saved": saved["saved"], "resumed": resumed}) + "\n")
            print(json.dumps({"resumed_at_step": step, "transitions": len(agent.memory)}), flush=True)

        obs, _ = reset_training()
        exploration.reset()
        episode_start = True
        while step < args.steps:
            stopping = episode_start and stop_request.exists()
            if episode_start and (save_due or stopping):
                save_resume()
                save_due = False
            if stopping:
                stop_request.unlink(missing_ok=True)
                status("stopped", training=summarize(list(train_env.recent)), godot_restarts=len(restarts))
                print(json.dumps({"stopped_at_step": step, "transitions": len(agent.memory)}), flush=True)
                return
            episode_start = False
            step += 1
            epsilon = epsilon_at(step, args)
            indices = exploration.choose(agent, obs, epsilon, args.explore_release)
            try:
                result = train_env.step(agent.quantizer.decode(indices))
            except BRIDGE_FAILURES as error:
                train_env.env = replace_godot(train_env.env, "train step", error)
                # The unfinished throw is dropped: its last decisions have no outcome to learn from.
                agent.pending.clear()
                obs, _ = reset_training()
                exploration.reset()
                episode_start = True
                result = None
            if result is not None:
                next_obs, reward, terminated, truncated, info = result
                # Split rewards: the motors learn from the environment's reward, the release
                # branch from its own.
                agent.remember(
                    obs, indices, (reward, release_reward(info)), next_obs,
                    terminated, terminated or truncated,
                )
                obs = next_obs
                if terminated or truncated:
                    obs, _ = reset_training()
                    exploration.reset()
                    episode_start = True
            if step >= args.warmup:
                loss = agent.learn(args.batch_size)
                if loss is not None:
                    losses.append(loss)
            if step % args.heartbeat_every == 0:
                status("running", training=summarize(list(train_env.recent)), godot_restarts=len(restarts))
            if step % args.eval_every and step != args.steps:
                continue
            validation = evaluate_with_restarts(agent, VALIDATION_SEEDS)
            score = checkpoint_score(validation)
            if score > best:
                best = score
                agent.save(output / "best.pt")
            agent.save(output / "last.pt")
            save_due = True
            # Every validated policy is kept, so a mid-training bowler can be picked later.
            agent.save(output / "models" / f"step-{step:09d}.pt")
            row = {
                "step": step,
                "seconds": round(time.perf_counter() - started),
                "epsilon": round(epsilon, 4),
                "mean_loss": float(np.mean(losses)) if losses else None,
                "episodes": train_env.all_episodes,
                "validation": validation["summary"],
                "training": summarize(list(train_env.recent)),
                "godot_restarts": len(restarts),
            }
            losses = []
            write_metrics(output, row)
            with (output / "validation-episodes.jsonl").open("a") as log:
                log.write(json.dumps({"step": step, "validation": validation}) + "\n")
            print(json.dumps(row), flush=True)
        status("testing")
        test = evaluate_with_restarts(BranchingDQN.load(output / "best.pt"), TEST_SEEDS)
        atomic_json(output / "test.json", test)
        status("finished", test=test["summary"])
        print(json.dumps({"test": test["summary"]}), flush=True)
    except BaseException as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if validation_env is not None:
            validation_env.close()
        if train_env is not None:
            train_env.close()


if __name__ == "__main__":
    main()
