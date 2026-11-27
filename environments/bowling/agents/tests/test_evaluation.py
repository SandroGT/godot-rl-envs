import json
from pathlib import Path

import pytest

from bowling_agents.evaluation import (
    TEST_SEEDS,
    VALIDATION_SEEDS,
    checkpoint_score,
    evaluate,
    load_policy,
    summarize,
)
from bowling_agents.runs import read_jsonl, recover_metrics, write_metrics
from bowling_env import BowlingEnv
from rl_bridge.env import _find_godot

CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"


def throw(pins=0, foul=False, progress=0.0, total=0.0, reason=None):
    return {
        "pins": pins, "progress": progress, "entered_lane": progress > 0, "foul": foul,
        "foul_reason": reason, "released": reason != "release_timeout", "control_decisions": 9,
        "release_head_height": 1.6, "return": total,
    }


def test_summary_rates():
    rows = [throw(10, progress=1.0, total=13.0), throw(3, progress=1.0, total=5.0),
            throw(foul=True, reason="fell", total=-1.0), throw(foul=True, reason="release_timeout", total=-1.0)]
    summary = summarize(rows)
    assert summary["episodes"] == 4 and summary["pins"] == 3.25
    assert summary["hit_rate"] == 0.5 and summary["strike_rate"] == 0.25
    assert summary["foul_rate"] == 0.5 and summary["fall_rate"] == 0.25
    assert summary["no_throw_rate"] == 0.25 and summary["release_rate"] == 0.75
    assert summarize([]) == {"episodes": 0}


def test_checkpoints_rank_by_legal_pins_and_progress_then_return():
    def result(rows):
        return {"summary": summarize(rows), "episodes": rows}

    rolls_far = result([throw(0, progress=0.8, total=1.0)])
    rolls_short = result([throw(0, progress=0.2, total=1.5)])
    fouls = result([throw(0, foul=True, progress=1.0, reason="foul_line", total=-1.0)])
    assert checkpoint_score(rolls_far) > checkpoint_score(rolls_short) > checkpoint_score(fouls)
    assert checkpoint_score(result([throw(0, total=0.2)])) > checkpoint_score(result([throw(0, total=0.1)]))


def test_seed_sets_do_not_overlap():
    assert len(VALIDATION_SEEDS) == 20 and len(TEST_SEEDS) == 100
    assert not set(VALIDATION_SEEDS) & set(TEST_SEEDS)


def test_metrics_are_set_aside_after_resuming_from_an_earlier_save(tmp_path):
    for step in (10, 20, 30):
        write_metrics(tmp_path, {"step": step, "seconds": step, "validation": {"pins": 1.0},
                                 "training": {"pins": 0.5}})
    (tmp_path / "validation-episodes.jsonl").write_text("")
    recover_metrics(tmp_path, 20)
    assert [row["step"] for row in read_jsonl(tmp_path / "history.jsonl")] == [10, 20]
    assert len((tmp_path / "metrics.csv").read_text().splitlines()) == 3
    assert read_jsonl(tmp_path / "recovery-after-20-history.jsonl")[0]["step"] == 30


def test_published_checkpoints_have_metadata():
    manifest = json.loads((CHECKPOINTS / "checkpoints.json").read_text(encoding="utf-8"))
    assert set(manifest["checkpoints"]) == {"sac", "sac-midway", "dqn", "dqn-midway"}
    for entry in manifest["checkpoints"].values():
        assert (CHECKPOINTS / entry["file"]).is_file()
        assert {"algorithm", "network", "hyperparameters", "training", "selection", "test"} <= set(entry)


def godot_available():
    try:
        _find_godot(None)
    except FileNotFoundError:
        return False
    return True


@pytest.mark.skipif(not godot_available(), reason="needs a Godot 4 executable")
@pytest.mark.parametrize("name", ["sac.zip", "dqn.pt"])
def test_published_bowlers_still_bowl(name):
    """If this fails, the environment is no longer the one the bowlers learned in. Physics is
    not bit-identical across machines, so the bar is well below their test scores (9.29, 8.99)."""
    with BowlingEnv() as env:
        result = evaluate(load_policy(CHECKPOINTS / name), env, TEST_SEEDS[:20])
    assert result["summary"]["pins"] >= 7.0 and result["summary"]["foul_rate"] <= 0.1
