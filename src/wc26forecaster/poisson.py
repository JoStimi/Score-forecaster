"""Poisson goal model and its calibration to the Elo expectancy (paper 3.3-3.6).

The Elo layer produces a single number, the win expectancy `We`. This module
turns that number into a full probability distribution over exact scorelines,
so that a *scoreline* can be reported rather than just a favourite.

The trick (3.5) is that the two teams' goal rates are not free parameters we fit
to data. We fix their sum to a tournament constant (`lambda_tot`) and choose the
split so that the goal model reproduces exactly the Elo win expectancy. That
leaves one degree of freedom, solved for uniquely (paper Lemma 1).
"""

from __future__ import annotations

import math

# Total-goals assumption lambda_tot (paper 3.4). Knockout is raised slightly to
# reflect the extra half-hour of extra time included in the recorded score.
LAMBDA_GROUP = 2.6
LAMBDA_KNOCKOUT = 2.7

# Goals grid: 0..MAX_GOALS on each side. The paper's reference code uses 10.
MAX_GOALS = 9


def poisson_pmf(k: int, rate: float) -> float:
    """P(X = k) for X ~ Poisson(rate)."""
    return math.exp(-rate) * rate ** k / math.factorial(k)


def _win_expectancy_of_rates(mu: float, nu: float, max_goals: int = MAX_GOALS) -> float:
    """g(mu) = P(A > B) + 1/2 * P(A = B) for independent Poisson margins (eq. 4).

    This is the goal model's own version of the Elo win expectancy. Calibration
    (below) chooses `mu` so that this equals the Elo `We`.
    """
    p_a = [poisson_pmf(i, mu) for i in range(max_goals + 1)]
    p_b = [poisson_pmf(j, nu) for j in range(max_goals + 1)]
    p_win = 0.0
    p_draw = 0.0
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = p_a[i] * p_b[j]
            if i > j:
                p_win += p
            elif i == j:
                p_draw += p
    return p_win + 0.5 * p_draw


def calibrate_rates(
    win_expectancy: float,
    lambda_tot: float,
    max_goals: int = MAX_GOALS,
    iterations: int = 60,
) -> tuple[float, float]:
    """Split `lambda_tot` into goal rates (mu, nu) matching `win_expectancy`.

    Solves g(mu) = We for mu on [0, lambda_tot] by bisection, with nu = lambda_tot - mu.
    Paper Lemma 1 proves g is continuous and strictly increasing, so the root is
    unique and bisection converges regardless of the starting bracket.
    """
    lo, hi = 0.0, lambda_tot
    mu = lambda_tot / 2.0
    for _ in range(iterations):
        mu = (lo + hi) / 2.0
        nu = lambda_tot - mu
        if _win_expectancy_of_rates(mu, nu, max_goals) < win_expectancy:
            lo = mu  # A is scoring too little; give it more of the total
        else:
            hi = mu
    return mu, lambda_tot - mu


def scoreline_matrix(mu: float, nu: float, max_goals: int = MAX_GOALS) -> list[list[float]]:
    """Full joint distribution P(A = i, B = j) over the goals grid (eq. 2).

    Under independence the joint factorises into the product of the two Poisson
    margins, so `matrix[i][j]` is simply P(A=i) * P(B=j).
    """
    p_a = [poisson_pmf(i, mu) for i in range(max_goals + 1)]
    p_b = [poisson_pmf(j, nu) for j in range(max_goals + 1)]
    return [[p_a[i] * p_b[j] for j in range(max_goals + 1)] for i in range(max_goals + 1)]


def lambda_for_stage(stage: str) -> float:
    """Pick lambda_tot for a stage label (group -> 2.6, anything else -> 2.7)."""
    return LAMBDA_GROUP if stage == "group" else LAMBDA_KNOCKOUT
