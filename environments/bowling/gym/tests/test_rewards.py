import pytest

from bowling_env.rewards import TERMS, lane_accuracy, lane_progress, reward_terms, total

UPRIGHT_BODY = {
    "Head": {"position": [0.0, 1.75, 12.0]},
    "Torso": {"rotation": [0.0, 0.0, 0.0, 1.0]},
}


def info(phase="control", **changes):
    base = {
        "phase": phase,
        "is_foul": False,
        "foul_reason": "",
        "pins_down_this_throw": 0,
        "body": UPRIGHT_BODY,
        "release": {},
        "ball_trajectory": [],
    }
    return base | changes


def straight_ball(x=0.0):
    """Samples of (z, x, ...) from the foul line to the pin deck."""
    return [[z, x, -8.0, 0.0] for z in (10.5, 9.0, 4.0, -2.0, -8.3)]


def test_holding_upright_pays_only_the_upright_bonus():
    terms = reward_terms(info())
    assert terms["upright"] == pytest.approx(0.25 / 60)
    assert total(terms) == terms["upright"]
    assert set(terms) == set(TERMS)


def test_a_low_body_earns_no_upright_bonus():
    low = {"Head": {"position": [0.0, 0.6, 12.0]}, "Torso": {"rotation": [0.0, 0.0, 0.0, 1.0]}}
    assert reward_terms(info(body=low))["upright"] == 0.0


def test_a_strike_down_the_middle():
    release = {"position": [0.0, 0.3, 10.5], "linear_velocity": [0.0, 0.0, -8.0]}
    terms = reward_terms(
        info("terminal", pins_down_this_throw=10, release=release, ball_trajectory=straight_ball())
    )
    expected = {
        "pins": 10, "lane_progress": 1, "release_speed": 1, "lane_accuracy": 1,
        "upright": 0, "penalty": 0,
    }
    assert terms == pytest.approx(expected)
    assert total(terms) == pytest.approx(13.0)


def test_a_foul_costs_one_and_pays_nothing_else():
    terms = reward_terms(
        info(
            "terminal",
            is_foul=True,
            foul_reason="foul_line",
            pins_down_this_throw=7,
            ball_trajectory=straight_ball(),
        )
    )
    assert total(terms) == -1.0
    assert terms["pins"] == 0.0


def test_a_ball_off_the_lane_earns_no_progress_and_less_accuracy():
    wide = straight_ball(x=1.525)  # One metre outside the lane's edge.
    assert lane_progress(info(ball_trajectory=wide)) == 0.0
    assert lane_accuracy(info(ball_trajectory=wide)) == pytest.approx(0.5)
    # A ball that never crosses the foul line.
    assert lane_accuracy(info(ball_trajectory=[[10.2, 0.0, 0.0, 0.0]])) == 0.0
