"""A calibrated Elo-Poisson exact-score forecaster for World Cup 2026.

Reference implementation of the method in J. Steimes, "A Calibrated Elo-Poisson
Method for Tournament Score Forecasting, and a Decision Rule for Reporting Under
an Exact-Score Bonus."

Public API:
    EloModel      - team ratings and the between-round update rule
    Forecaster    - the full ratings -> goal rates -> scoreline pipeline
    Forecast      - the result object returned by Forecaster.predict
"""

from .elo import EloModel, expected_score
from .forecaster import Forecast, Forecaster
from .poisson import calibrate_rates, scoreline_matrix
from .reporting import ev_optimal_report, heuristic_report

__all__ = [
    "EloModel",
    "expected_score",
    "Forecaster",
    "Forecast",
    "calibrate_rates",
    "scoreline_matrix",
    "ev_optimal_report",
    "heuristic_report",
]

__version__ = "0.1.0"
