"""Tests for the Elo layer (paper 3.2, 3.7)."""

from wc26forecaster.elo import (
    EloModel,
    expected_score,
    goal_difference_multiplier,
)


def test_expected_score_endpoints():
    assert expected_score(0) == 0.5
    assert round(expected_score(400), 3) == 0.909  # ~0.91 in the paper
    # A rating edge and its negation are mirror images.
    assert round(expected_score(250) + expected_score(-250), 6) == 1.0


def test_goal_difference_multiplier():
    assert goal_difference_multiplier(0) == 1.0
    assert goal_difference_multiplier(1) == 1.0
    assert goal_difference_multiplier(-2) == 1.5
    assert goal_difference_multiplier(3) == (11 + 3) / 8  # 1.75
    assert goal_difference_multiplier(4) == (11 + 4) / 8  # 1.875


def test_home_bonus_only_for_host():
    elo = EloModel({"USA": 1800, "Brazil": 2000})
    with_host = elo.win_expectancy("USA", "Brazil", host="USA")
    without = elo.win_expectancy("USA", "Brazil", host=None)
    assert with_host > without  # +70 helps the host


def test_update_conserves_rating():
    elo = EloModel({"A": 2000, "B": 2000})
    total_before = elo.ratings["A"] + elo.ratings["B"]
    elo.update("A", "B", 2, 0)  # A wins clearly
    assert elo.ratings["A"] > 2000 and elo.ratings["B"] < 2000
    assert round(elo.ratings["A"] + elo.ratings["B"], 6) == total_before


def test_penalty_shootout_counts_as_draw():
    """A shootout leaves the recorded 120' score level, so both models move as
    for a draw regardless of who advanced."""
    won = EloModel({"A": 2000, "B": 1900})
    drew = EloModel({"A": 2000, "B": 1900})
    won.update("A", "B", 1, 1, penalties=True)
    drew.update("A", "B", 1, 1, penalties=False)
    assert won.ratings == drew.ratings
