"""Which single scoreline to report (paper Section 4 — the central contribution).

The pool's scoring is *improper*: an exactly correct scoreline pays `Ve`, a
correct result (win/draw/loss) with the wrong score pays `Vt < Ve`, and a wrong
result pays nothing. Because of that, the best scoreline to *report* is not
simply the most probable scoreline in the model. It has to be derived from the
scoring scheme itself.

The expected value of reporting cell (i, j) decomposes (paper eq. 9) into

    EV(i, j) = Vt * P(outcome of (i,j))      # the "outcome term"
             + (Ve - Vt) * P(i, j)           # the "exact term"

The outcome term depends only on which result you back; the exact term is a
tie-break within that result. This module implements the report that maximises
EV (Proposition 1), plus the two heuristics the paper discusses.
"""

from __future__ import annotations

# Competition scoring ratio Ve/Vt, held fixed across rounds (paper eq. 8).
VE_OVER_VT = 1.5


def outcome_of(i: int, j: int) -> str:
    """Result of scoreline (i, j) from team A's perspective: 'W', 'D', or 'L'."""
    if i > j:
        return "W"
    if i == j:
        return "D"
    return "L"


def outcome_probabilities(matrix: list[list[float]]) -> dict[str, float]:
    """Total model probability of each result by summing the relevant cells."""
    probs = {"W": 0.0, "D": 0.0, "L": 0.0}
    for i, row in enumerate(matrix):
        for j, p in enumerate(row):
            probs[outcome_of(i, j)] += p
    return probs


def modal_cell(matrix: list[list[float]], restrict_to: str | None = None) -> tuple[int, int]:
    """Most probable cell, optionally restricted to one outcome ('W'/'D'/'L').

    With `restrict_to=None` this is the raw global mode m* = argmax P(i, j).
    """
    best_cell = (0, 0)
    best_p = -1.0
    for i, row in enumerate(matrix):
        for j, p in enumerate(row):
            if restrict_to is not None and outcome_of(i, j) != restrict_to:
                continue
            if p > best_p:
                best_p, best_cell = p, (i, j)
    return best_cell


def raw_mode(matrix: list[list[float]]) -> tuple[int, int]:
    """The single most likely scoreline in the whole grid (m*, paper 4.4)."""
    return modal_cell(matrix)


def ev_optimal_report(
    matrix: list[list[float]], ve_over_vt: float = VE_OVER_VT
) -> tuple[int, int]:
    """Expected-value-optimal scoreline (Proposition 1) — the repo default.

    Evaluate the three candidate cells (the modal cell of each of W, D, L) and
    pick the one with the highest expected value. Equivalently: choose the
    outcome, then report its most likely scoreline. Setting Vt = 1 and
    Ve = `ve_over_vt` is without loss of generality since EV scales linearly.
    """
    vt = 1.0
    ve = ve_over_vt
    outcome_p = outcome_probabilities(matrix)

    best_cell = (0, 0)
    best_ev = -1.0
    for outcome in ("W", "D", "L"):
        cell = modal_cell(matrix, restrict_to=outcome)
        i, j = cell
        ev = vt * outcome_p[outcome] + (ve - vt) * matrix[i][j]
        if ev > best_ev:
            best_ev, best_cell = ev, cell
    return best_cell


def heuristic_report(matrix: list[list[float]], win_expectancy: float) -> tuple[int, int]:
    """The during-tournament heuristic (paper Appendix A): raw mode, but if it is
    a draw, promote it to a favourite-by-one scoreline (1-1 -> 2-1).

    Section 6.5 shows this is NOT expected-value-optimal for a favourite whose
    win expectancy is in roughly [0.50, 0.66] (there the optimum is 1-0), but it
    is retained so the backtest can reproduce the paper's comparison.
    """
    i, j = raw_mode(matrix)
    if i == j:  # resolve a modal draw toward the favourite
        if win_expectancy >= 0.5:
            i += 1
        else:
            j += 1
    return i, j


def critical_ratio(matrix: list[list[float]]) -> float | None:
    """The scoring ratio r* above which chasing the global mode is EV-optimal
    (paper Proposition 2). Returns None when the global mode already sits inside
    the most probable outcome (the two heuristics agree, so there is no threshold).
    """
    outcome_p = outcome_probabilities(matrix)
    global_mode = raw_mode(matrix)
    mode_outcome = outcome_of(*global_mode)
    best_outcome = max(outcome_p, key=outcome_p.get)
    if best_outcome == mode_outcome:
        return None
    m_best = modal_cell(matrix, restrict_to=best_outcome)
    p_mstar = matrix[global_mode[0]][global_mode[1]]
    p_mbest = matrix[m_best[0]][m_best[1]]
    return 1.0 + (outcome_p[best_outcome] - outcome_p[mode_outcome]) / (p_mstar - p_mbest)
