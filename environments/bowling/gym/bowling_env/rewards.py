"""The bowling reward: what a throw is paid, term by term.

Pins are the goal. Before any pin falls a policy needs a signal that tells promising throws
apart, so a legal throw is also paid for how far the ball stays on the lane, how fast it leaves
the hand toward the head pin and where it crosses the foul line. Holding the body upright earns
a small bonus at every decision, and a foul costs one point.

Everything about the throw is paid with the release decision: after it the ball rolls and the
pins fall without further decisions.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FOUL_LINE_Z = 10.0
PIN_DECK_Z = -8.3
LANE_HALF_WIDTH = 0.525
HEAD_PIN_XZ = (0.0, -9.0)  # The head pin's starting position.
FULL_SPEED = 8.0  # Metres per second; faster releases earn no more.
UPRIGHT_BUDGET = 0.25  # The most the upright bonus can add up to over the 60 decisions.
DECISIONS = 60
FOUL_PENALTY = 1.0

TERMS: tuple[str, ...] = ("pins", "lane_progress", "release_speed", "lane_accuracy", "upright", "penalty")


def lane_progress(info: dict[str, Any]) -> float:
    """Fraction of the lane, foul line to pin deck, the ball covered before leaving the lane."""
    furthest = FOUL_LINE_Z
    for z, x, *_ in info.get("ball_trajectory", []):
        if z < FOUL_LINE_Z:
            if abs(x) > LANE_HALF_WIDTH:
                break
            furthest = min(furthest, z)
    return float(np.clip((FOUL_LINE_Z - furthest) / (FOUL_LINE_Z - PIN_DECK_Z), 0.0, 1.0))


def release_speed(info: dict[str, Any]) -> float:
    """Horizontal release speed toward the head pin, as a fraction of 8 m/s (0 to 1).

    Only speed in the aimed direction counts, so this grades both power and aim, also on
    throws that miss the lane.
    """
    release = info.get("release") or {}
    if "linear_velocity" not in release:
        return 0.0
    velocity = np.array(release["linear_velocity"])[[0, 2]]
    aim = np.array(HEAD_PIN_XZ) - np.array(release["position"])[[0, 2]]
    return float(np.clip(velocity @ aim / np.linalg.norm(aim) / FULL_SPEED, 0.0, 1.0))


def lane_accuracy(info: dict[str, Any], falloff: float = 2.0) -> float:
    """Where the ball crosses the foul line: 1 inside our lane, 0 at ``falloff`` metres beyond.

    In our lane beats a near miss, which beats a ball crossing other lanes. A ball that never
    reaches the foul line scores 0.
    """
    for z, x, *_ in info.get("ball_trajectory", []):
        if z < FOUL_LINE_Z:
            outside = max(0.0, abs(x) - LANE_HALF_WIDTH)
            return float(np.clip(1.0 - outside / falloff, 0.0, 1.0))
    return 0.0


def upright_bonus(info: dict[str, Any]) -> float:
    """A decision's share of the upright budget: head height times how vertical the torso is."""
    body = info["body"]
    height = float(np.clip((body["Head"]["position"][1] - 0.6) / 1.1, 0, 1))
    # Vertical component of the torso's local up axis after its quaternion rotation.
    x, _, z, _ = body["Torso"]["rotation"]
    torso_up = float(np.clip(1 - 2 * (x * x + z * z), 0, 1))
    return float(UPRIGHT_BUDGET * height * torso_up / DECISIONS)


def released_over_lane(info: dict[str, Any]) -> bool:
    """Was the ball let go above the lane (within the lane's half width)?"""
    position = (info.get("release") or {}).get("position")
    return position is not None and abs(float(position[0])) <= LANE_HALF_WIDTH


def ball_entered_lane(info: dict[str, Any]) -> bool:
    """Did the ball pass the foul line inside the lane? (It may still end in the gutter.)"""
    return any(
        PIN_DECK_Z <= z < FOUL_LINE_Z and abs(x) <= LANE_HALF_WIDTH
        for z, x, *_ in info.get("ball_trajectory", [])
    )


def reward_terms(info: dict[str, Any]) -> dict[str, float]:
    """The reward of one decision, split into its terms (``TERMS``); their sum is the reward.

    | Term | Amount | Paid |
    |---|---|---|
    | ``pins`` | 0 to 10 | with the release decision, if the throw is legal |
    | ``lane_progress`` | 0 to 1 | with the release decision, if the throw is legal |
    | ``release_speed`` | 0 to 1 | with the release decision, if the throw is legal |
    | ``lane_accuracy`` | 0 to 1, multiplied by lane progress | with the release decision, if legal |
    | ``upright`` | at most 0.25 over 60 decisions | at every decision while holding the ball |
    | ``penalty`` | -1 | with the decision that ends the episode in a foul |
    """
    terms: dict[str, float] = dict.fromkeys(TERMS, 0.0)
    if info["is_foul"]:
        terms["penalty"] = -FOUL_PENALTY
    elif info["phase"] == "terminal":
        progress = lane_progress(info)
        terms["pins"] = float(info["pins_down_this_throw"])
        terms["lane_progress"] = progress
        terms["release_speed"] = release_speed(info)
        # A ball that stops near the foul line earns little for crossing it in the right place.
        terms["lane_accuracy"] = lane_accuracy(info) * progress
    elif info["phase"] == "control":
        terms["upright"] = upright_bonus(info)
    return terms


def total(terms: dict[str, float]) -> float:
    return (
        terms["pins"]
        + terms["lane_progress"]
        + terms["upright"]
        + terms["release_speed"]
        + terms["lane_accuracy"]
        + terms["penalty"]
    )
