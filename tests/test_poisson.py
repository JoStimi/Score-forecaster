"""Tests for the Poisson goal model and calibration (paper 3.3-3.6, Lemmas 1-2)."""

import math

from wc26forecaster.poisson import (
    LAMBDA_GROUP,
    calibrate_rates,
    poisson_pmf,
    scoreline_matrix,
    _win_expectancy_of_rates,
)


def test_pmf_is_a_distribution():
    total = sum(poisson_pmf(k, 2.6) for k in range(30))
    assert math.isclose(total, 1.0, abs_tol=1e-9)


def test_calibration_reproduces_win_expectancy():
    """The whole point of 3.5: the calibrated rates reproduce the Elo We."""
    for we in (0.50, 0.58, 0.72, 0.90):
        mu, nu = calibrate_rates(we, LAMBDA_GROUP)
        assert math.isclose(mu + nu, LAMBDA_GROUP, abs_tol=1e-9)
        assert math.isclose(_win_expectancy_of_rates(mu, nu), we, abs_tol=1e-3)


def test_calibration_is_monotone_in_we():
    """Lemma 1: g is strictly increasing, so a bigger favourite gets more goals."""
    mu_even, _ = calibrate_rates(0.50, LAMBDA_GROUP)
    mu_fav, _ = calibrate_rates(0.75, LAMBDA_GROUP)
    assert mu_fav > mu_even


def test_separable_mode_matches_floor_of_rates():
    """Lemma 2: the joint mode is (floor mu, floor nu)."""
    mu, nu = calibrate_rates(0.80, LAMBDA_GROUP)
    matrix = scoreline_matrix(mu, nu)
    best = max(
        ((i, j) for i in range(len(matrix)) for j in range(len(matrix))),
        key=lambda c: matrix[c[0]][c[1]],
    )
    assert best == (math.floor(mu), math.floor(nu))


def test_matrix_sums_to_one():
    mu, nu = calibrate_rates(0.6, LAMBDA_GROUP)
    total = sum(p for row in scoreline_matrix(mu, nu) for p in row)
    assert total > 0.999  # 0..9 grid captures nearly all the mass
