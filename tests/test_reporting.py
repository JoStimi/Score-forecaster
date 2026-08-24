"""Tests for the reporting decision rule (paper Section 4)."""

from wc26forecaster.poisson import LAMBDA_GROUP, LAMBDA_KNOCKOUT, calibrate_rates, scoreline_matrix
from wc26forecaster.reporting import (
    ev_optimal_report,
    heuristic_report,
    outcome_of,
    outcome_probabilities,
    raw_mode,
)


def _matrix_for(we, lam=LAMBDA_GROUP):
    mu, nu = calibrate_rates(we, lam)
    return scoreline_matrix(mu, nu), we


def test_rule_essentially_never_reports_a_draw():
    """A structural consequence of Corollary 2. With lambda_tot ~ 2.6, the goal
    model always puts more mass on 'a team wins' than on 'draw' (at a coin-flip
    P(win) = P(loss) ~= 0.37 each vs P(draw) ~= 0.26). So the EV-optimal rule
    backs a winner across the whole range of win expectancies -- it never forces
    the 1-1 that is often the single most likely *cell*."""
    for we in (0.50, 0.55, 0.60, 0.70, 0.80, 0.90):
        matrix, _ = _matrix_for(we)
        assert outcome_of(*ev_optimal_report(matrix)) in ("W", "L")


def test_coin_flip_reports_one_nil():
    """At an exact 50/50 the modal winning cell is 1-0 (tie-break to team A)."""
    matrix, _ = _matrix_for(0.50)
    assert ev_optimal_report(matrix) == (1, 0)


def test_corollary_2_do_not_force_a_draw_when_favoured():
    """A clear favourite should be reported as a win, not the raw modal draw."""
    matrix, we = _matrix_for(0.72)
    assert outcome_of(*ev_optimal_report(matrix)) == "W"


def test_favourite_by_one_slice_prefers_1_0_over_2_1():
    """Section 6.5 / Corollary 2: for We in [0.50, 0.66] the EV-optimal report is
    1-0, whereas the during-tournament heuristic promotes the draw to 2-1."""
    matrix, we = _matrix_for(0.58, LAMBDA_KNOCKOUT)
    assert ev_optimal_report(matrix) == (1, 0)
    assert heuristic_report(matrix, we) == (2, 1)


def test_corollary_1_never_report_a_flashy_score():
    """Within the backed outcome, the reported cell is that outcome's modal cell,
    never a less likely 'flashy' scoreline of the same outcome."""
    matrix, we = _matrix_for(0.85)
    report = ev_optimal_report(matrix)
    winning_cells = [
        (i, j) for i in range(len(matrix)) for j in range(len(matrix)) if i > j
    ]
    modal_win = max(winning_cells, key=lambda c: matrix[c[0]][c[1]])
    assert report == modal_win


def test_outcome_probabilities_sum_to_one():
    matrix, _ = _matrix_for(0.6)
    probs = outcome_probabilities(matrix)
    assert 0.999 < sum(probs.values()) <= 1.0000001
