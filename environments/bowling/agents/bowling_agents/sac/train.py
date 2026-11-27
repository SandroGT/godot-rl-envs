"""Train Soft Actor-Critic (Stable-Baselines3) on the bowling environment.

    python -m bowling_agents.sac.train --name my-sac

The defaults are the settings of the published ``sac`` checkpoint: the actor outputs the 27
continuous controls directly, so SAC needs none of the discretization the DQN does. The
published bowler was chosen at 930,000 decisions (about 5 hours with several runs sharing one
CPU). Not every seed learns to bowl within a million decisions.

**Stop and resume.** Every ``--checkpoint-every`` decisions the run saves its model, replay
memory and random states into its ``resume`` folder (two alternating slots, so an interrupted
save leaves the previous one whole). An empty file named ``stop-request`` in the run's folder
asks it to validate, save and stop. ``--resume`` continues from the last save with a new
episode; the total ``--steps`` may be raised to train for longer.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np

from bowling_env import BowlingEnv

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
    atomic_copy,
    atomic_json,
    recover_metrics,
    replace_with_retry,
    run_lock,
    write_metrics,
    write_status,
)

RESUME_FOLDER = "resume"
# Arguments that define the experiment; a resumed run must not change them.
FIXED_ON_RESUME = ("seed", "hidden_size", "learning_rate", "gamma", "memory_size", "batch_size")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="The run's folder under --output-root.")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1_000_000, help="Training decisions.")
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=128,
        help="Width of both hidden layers in the actor and in each critic.",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--memory-size", type=int, default=100_000, help="Replay memory, in transitions.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1_000, help="Decisions before learning starts.")
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--checkpoint-every", type=int, default=100_000)
    parser.add_argument("--heartbeat-every", type=int, default=1_000)
    parser.add_argument("--output-root", type=Path, default=Path("runs/sac"))
    parser.add_argument("--godot-path")
    parser.add_argument("--resume", action="store_true", help="Continue the run from its last save.")
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.checkpoint_every, args.heartbeat_every) <= 0:
        parser.error("Budgets and intervals must be positive.")
    if args.checkpoint_every % args.eval_every:
        parser.error("--checkpoint-every must be a multiple of --eval-every.")
    return parser, args


def main():
    parser, args = parse_arguments()
    output = args.output_root / args.name
    config = json.loads(json.dumps(vars(args), default=str))
    if args.resume:
        if not (output / "resume.json").exists():
            parser.error(f"No saved training state in {output}.")
        saved = json.loads((output / "config.json").read_text())
        changed = [key for key in FIXED_ON_RESUME if saved.get(key) != config[key]]
        if changed:
            parser.error(f"A resumed run cannot change: {', '.join(changed)}.")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with run_lock(output):
        atomic_json(output / "resume-request.json" if args.resume else output / "config.json", config)
        train(args, output)


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".pending.zip")
    model.save(temporary)
    replace_with_retry(temporary, path)


def save_resume(output, model, train_env, state):
    """Write a complete save into the slot not used last time, then point ``resume.json`` at
    it. The slot before stays usable if this save is interrupted."""
    import torch

    pointer_path = output / "resume.json"
    previous = json.loads(pointer_path.read_text()) if pointer_path.exists() else {}
    slot_name = "state-b" if previous.get("slot") == "state-a" else "state-a"
    slot = output / RESUME_FOLDER / slot_name
    slot.mkdir(parents=True, exist_ok=True)
    save_model(model, slot / "model.zip")
    model.save_replay_buffer(slot / "replay.pkl")
    atomic_copy(output / "best.zip", slot / "best.zip")
    rng = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "action_space": train_env.action_space.np_random.bit_generator.state,
    }
    with (slot / "rng.pkl").open("wb") as stream:
        pickle.dump(rng, stream, protocol=pickle.HIGHEST_PROTOCOL)
    metadata = {
        **state,
        "step": model.num_timesteps,
        "gradient_updates": model._n_updates,
        "training_seed_rng": train_env.rng.bit_generator.state,
        "recent_episodes": list(train_env.recent),
        "completed_training_episodes": train_env.all_episodes,
    }
    atomic_json(slot / "metadata.json", metadata)
    atomic_json(pointer_path, {"slot": slot_name, "step": model.num_timesteps})


def load_resume(output, model_class, train_env):
    """Restore the last complete save. The unfinished throw is not part of it: training
    continues with a new episode."""
    import torch

    pointer = json.loads((output / "resume.json").read_text())
    if pointer["slot"] not in ("state-a", "state-b"):
        raise ValueError("Invalid resume slot.")
    slot = output / RESUME_FOLDER / pointer["slot"]
    state = json.loads((slot / "metadata.json").read_text())
    if state["step"] != pointer["step"]:
        raise ValueError("The resume pointer and its save disagree.")
    model = model_class.load(slot / "model.zip", env=train_env, device="cpu", force_reset=True)
    model.load_replay_buffer(slot / "replay.pkl")
    if model.num_timesteps != state["step"] or model._n_updates != state["gradient_updates"]:
        raise ValueError("The saved model and its metadata disagree.")
    train_env.rng.bit_generator.state = state["training_seed_rng"]
    train_env.recent.extend(state["recent_episodes"])
    train_env.all_episodes = state["completed_training_episodes"]
    # Files written by this script itself, not pickles from elsewhere.
    with (slot / "rng.pkl").open("rb") as stream:
        rng = pickle.load(stream)
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    train_env.action_space.np_random.bit_generator.state = rng["action_space"]
    atomic_copy(slot / "best.zip", output / "best.zip")
    atomic_copy(slot / "model.zip", output / "last.zip")
    recover_metrics(output, state["step"])
    return model, state


def train(args, output):
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.logger import configure

    torch.set_num_threads(1)
    train_env = validation_env = None
    model = None
    started = time.perf_counter()
    elapsed_offset = 0.0
    best = (-1.0, float("-inf"))

    def elapsed():
        return elapsed_offset + time.perf_counter() - started

    def status(state, **extra):
        write_status(
            output / "status.json",
            {
                "status": state,
                "pid": os.getpid(),
                "step": model.num_timesteps if model is not None else 0,
                "target_steps": args.steps,
                "seconds": round(elapsed(), 2),
                "updated_unix": time.time(),
                **extra,
            },
        )

    try:
        status("starting")
        simulation = BowlingEnv(godot_path=args.godot_path)
        train_env = TrainingThrows(simulation, args.seed)
        validation_env = BowlingEnv(godot_path=args.godot_path)
        atomic_json(output / "environment.json", simulation.description)
        if args.resume:
            model, state = load_resume(output, SAC, train_env)
            elapsed_offset = state["elapsed_seconds"]
            best = tuple(state["best_score"])
            if args.steps <= model.num_timesteps:
                raise ValueError("The total decision budget must exceed the saved step.")
        else:
            model = SAC(
                "MlpPolicy",
                train_env,
                policy_kwargs={"net_arch": [args.hidden_size, args.hidden_size]},
                learning_rate=args.learning_rate,
                gamma=args.gamma,
                buffer_size=args.memory_size,
                learning_starts=args.warmup,
                batch_size=args.batch_size,
                # The entropy coefficient is learned, starting low: at SAC's usual 1.0 the
                # entropy bonus of 27 controls outweighs the small bowling rewards.
                ent_coef="auto_0.01",
                seed=args.seed,
                device="cpu",
            )
        # An explicit log folder per session, instead of a timestamped one in the temp folder.
        log_folder = output / "sb3" / f"session-{model.num_timesteps:09d}-{time.time_ns()}"
        model.set_logger(configure(str(log_folder), ["csv"]))
        stop_request = output / STOP_REQUEST
        stop_request.unlink(missing_ok=True)  # A request left from an earlier stop is not a new one.
        while model.num_timesteps < args.steps:
            step = model.num_timesteps
            next_validation = (step // args.eval_every + 1) * args.eval_every
            next_heartbeat = (step // args.heartbeat_every + 1) * args.heartbeat_every
            next_step = min(args.steps, next_validation, next_heartbeat)
            model.learn(next_step - step, reset_num_timesteps=False)
            stopped = stop_request.exists()
            status("running", training=summarize(list(train_env.recent)))
            if model.num_timesteps < min(next_validation, args.steps) and not stopped:
                continue
            validation = evaluate(model, validation_env, VALIDATION_SEEDS)
            score = checkpoint_score(validation)
            if score > best:
                best = score
                save_model(model, output / "best.zip")
            save_model(model, output / "last.zip")
            # Every validated policy is kept, so a mid-training bowler can be picked later.
            save_model(model, output / "models" / f"step-{model.num_timesteps:09d}.zip")
            row = {
                "step": model.num_timesteps,
                "seconds": round(elapsed()),
                "episodes": train_env.all_episodes,
                "validation": validation["summary"],
                "training": summarize(list(train_env.recent)),
            }
            write_metrics(output, row)
            with (output / "validation-episodes.jsonl").open("a") as log:
                log.write(json.dumps({"step": model.num_timesteps, "validation": validation}) + "\n")
            print(json.dumps(row), flush=True)
            finished = model.num_timesteps >= args.steps
            if model.num_timesteps % args.checkpoint_every == 0 or finished or stopped:
                status("saving")
                save_resume(output, model, train_env, {"elapsed_seconds": elapsed(), "best_score": best})
            if stopped:
                stop_request.unlink(missing_ok=True)
                status("stopped", validation=validation["summary"])
                return
        status("testing")
        test = evaluate(SAC.load(output / "best.zip", device="cpu"), validation_env, TEST_SEEDS)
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
