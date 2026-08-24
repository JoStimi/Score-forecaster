"""The full three-stage pipeline: ratings -> goal rates -> reported scoreline.

This is the object a reader (or a Scorito entry) actually uses:

    >>> from wc26forecaster import EloModel, Forecaster
    >>> elo = EloModel({"Spain": 2160, "Argentina": 2114})
    >>> Forecaster(elo).predict("Spain", "Argentina", stage="final")
    Forecast(scoreline=(1, 0), favourite='Spain', win_expectancy=0.56, ...)
"""

from __future__ import annotations

from dataclasses import dataclass

from .elo import EloModel
from .poisson import calibrate_rates, lambda_for_stage, scoreline_matrix
from .reporting import (
    VE_OVER_VT,
    ev_optimal_report,
    heuristic_report,
    outcome_probabilities,
)


@dataclass
class Forecast:
    """The result of forecasting one match, from team A's perspective."""

    team_a: str
    team_b: str
    scoreline: tuple[int, int]      # the single scoreline to report
    favourite: str                  # the team the model backs to win
    win_expectancy: float           # We for team A (paper eq. 1)
    goal_rates: tuple[float, float]  # (mu, nu), team A's and B's expected goals
    outcome_probabilities: dict[str, float]  # P(A win / draw / A lose)

    def __repr__(self) -> str:  # concise, readable in a REPL or notebook
        i, j = self.scoreline
        return (
            f"Forecast({self.team_a} {i}-{j} {self.team_b}, "
            f"favourite={self.favourite!r}, We={self.win_expectancy:.2f})"
        )


class Forecaster:
    """Compose the Elo, Poisson and reporting layers into one `predict` call."""

    def __init__(self, elo: EloModel, rule: str = "ev_optimal", ve_over_vt: float = VE_OVER_VT):
        if rule not in ("ev_optimal", "heuristic"):
            raise ValueError("rule must be 'ev_optimal' or 'heuristic'")
        self.elo = elo
        self.rule = rule
        self.ve_over_vt = ve_over_vt

    def predict(
        self, team_a: str, team_b: str, stage: str = "group", host: str | None = None
    ) -> Forecast:
        """Forecast one match. `stage` picks lambda_tot; `host` grants the +70 bonus."""
        we = self.elo.win_expectancy(team_a, team_b, host)
        lambda_tot = lambda_for_stage(stage)
        mu, nu = calibrate_rates(we, lambda_tot)
        matrix = scoreline_matrix(mu, nu)

        if self.rule == "ev_optimal":
            scoreline = ev_optimal_report(matrix, self.ve_over_vt)
        else:
            scoreline = heuristic_report(matrix, we)

        favourite = team_a if we >= 0.5 else team_b
        return Forecast(
            team_a=team_a,
            team_b=team_b,
            scoreline=scoreline,
            favourite=favourite,
            win_expectancy=we,
            goal_rates=(mu, nu),
            outcome_probabilities=outcome_probabilities(matrix),
        )
