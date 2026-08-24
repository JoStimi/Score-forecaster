"""Backtest harness: replay a whole tournament and report real accuracy.

Runs the full pipeline match-by-match in chronological order, refreshing ratings
after each game exactly as in a live tournament (paper 3.7), and scores the
forecasts at three levels:

    * exact score   - the reported scoreline is exactly right
    * outcome       - the right result (win/draw/loss), score may be wrong
    * goal diff     - the right goal difference (a middle ground between the two)

It also reproduces the paper's two headline analyses: the value decomposition
against fixed strategies (Section 6.4, Table 2) and the EV-optimal-vs-heuristic
reporting comparison (Section 6.5).

Run it with:  python -m wc26forecaster.backtest
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass

from .data import Match, load_matches, load_ratings
from .elo import EloModel
from .forecaster import Forecaster

# Per-round competition points, exact / outcome (paper Section 5). Ratio 1.5.
ROUND_POINTS = {
    "group": (45, 30),
    "r32": (90, 60),
    "r16": (135, 90),
    "qf": (180, 120),
    "sf": (225, 150),
    "final": (270, 180),
    "third": (270, 180),
}

ROUND_ORDER = ["group", "r32", "r16", "qf", "sf", "final", "third"]
ROUND_LABELS = {
    "group": "Group",
    "r32": "Round of 32",
    "r16": "Round of 16",
    "qf": "Quarter-final",
    "sf": "Semi-final",
    "final": "Final",
    "third": "Third place",
}


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (paper uses these throughout)."""
    if n == 0:
        return (0.0, 0.0)
    phat = hits / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    margin = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _result_sign(goals_a: int, goals_b: int, penalties: bool) -> int:
    """+1 A win, 0 draw, -1 A loss on the recorded score (a shootout is a draw)."""
    if penalties or goals_a == goals_b:
        return 0
    return 1 if goals_a > goals_b else -1


def score_report(report: tuple[int, int], match: Match) -> int:
    """Competition points a reported scoreline earns against the actual result."""
    exact_pts, outcome_pts = ROUND_POINTS[match.round]
    actual = (match.home_goals, match.away_goals)
    if report == actual:
        return exact_pts
    report_sign = 1 if report[0] > report[1] else (0 if report[0] == report[1] else -1)
    actual_sign = _result_sign(match.home_goals, match.away_goals, match.penalties)
    return outcome_pts if report_sign == actual_sign else 0


@dataclass
class Tally:
    """Running hit counts at the three accuracy levels."""

    n: int = 0
    exact: int = 0
    outcome: int = 0
    goal_diff: int = 0

    def add(self, report: tuple[int, int], match: Match) -> None:
        self.n += 1
        actual = (match.home_goals, match.away_goals)
        if report == actual:
            self.exact += 1
        report_sign = 1 if report[0] > report[1] else (0 if report[0] == report[1] else -1)
        actual_sign = _result_sign(match.home_goals, match.away_goals, match.penalties)
        if report_sign == actual_sign:
            self.outcome += 1
        if report[0] - report[1] == match.home_goals - match.away_goals:
            self.goal_diff += 1


def run_backtest(matches: list[Match], seed_ratings: dict[str, float], rule: str = "ev_optimal"):
    """Replay the tournament with one reporting rule. Returns per-round + overall
    tallies and the model's total competition points."""
    elo = EloModel(dict(seed_ratings))
    forecaster = Forecaster(elo, rule=rule)

    by_round: dict[str, Tally] = defaultdict(Tally)
    overall = Tally()
    knockout = Tally()
    total_points = 0

    for m in matches:
        if m.team_home not in elo.ratings or m.team_away not in elo.ratings:
            # A team with no seed rating cannot be forecast; skip and warn later.
            continue
        forecast = forecaster.predict(m.team_home, m.team_away, stage=m.stage, host=m.host)
        report = forecast.scoreline

        by_round[m.round].add(report, m)
        overall.add(report, m)
        if m.round != "group":
            knockout.add(report, m)
        total_points += score_report(report, m)

        # Refresh ratings on the actual result before the next match (3.7).
        elo.update(m.team_home, m.team_away, m.home_goals, m.away_goals,
                   host=m.host, penalties=m.penalties)

    return {"by_round": by_round, "overall": overall, "knockout": knockout,
            "total_points": total_points}


def _favourite_fixed_points(matches: list[Match], seed_ratings: dict[str, float],
                            fav_score: tuple[int, int] | None) -> int:
    """Points from a fixed strategy (paper Table 2).

    `fav_score` = (winner_goals, loser_goals) reported for the model's favourite
    every match; `None` means the rating-free 'always 1-1' strategy.
    """
    elo = EloModel(dict(seed_ratings))
    forecaster = Forecaster(elo)
    total = 0
    for m in matches:
        if m.team_home not in elo.ratings or m.team_away not in elo.ratings:
            continue
        if fav_score is None:
            report = (1, 1)
        else:
            we = elo.win_expectancy(m.team_home, m.team_away, m.host)
            hi, lo = fav_score
            report = (hi, lo) if we >= 0.5 else (lo, hi)
        total += score_report(report, m)
        elo.update(m.team_home, m.team_away, m.home_goals, m.away_goals,
                   host=m.host, penalties=m.penalties)
    return total


def _fmt_row(label: str, t: Tally) -> str:
    if t.n == 0:
        return f"  {label:<14} {'0':>4}"
    ex_lo, ex_hi = wilson_interval(t.exact, t.n)
    ou_lo, ou_hi = wilson_interval(t.outcome, t.n)
    gd = t.goal_diff / t.n
    return (
        f"  {label:<14} {t.n:>4}   "
        f"{t.exact / t.n:>5.0%} [{ex_lo:.0%},{ex_hi:.0%}]   "
        f"{gd:>5.0%}   "
        f"{t.outcome / t.n:>5.0%} [{ou_lo:.0%},{ou_hi:.0%}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest the WC2026 score forecaster.")
    parser.add_argument("--rule", choices=["ev_optimal", "heuristic"], default="ev_optimal",
                        help="Reporting rule for the headline table (default: ev_optimal).")
    parser.add_argument("--matches", default=None, help="Path to matches.csv")
    parser.add_argument("--ratings", default=None, help="Path to ratings_seed.csv")
    args = parser.parse_args()

    matches = load_matches(args.matches)
    seed = load_ratings(args.ratings)

    missing = {t for m in matches for t in (m.team_home, m.team_away) if t not in seed}
    forecastable = [m for m in matches if m.team_home in seed and m.team_away in seed]

    res = run_backtest(matches, seed, rule=args.rule)

    print(f"\nWorld Cup 2026 backtest  —  reporting rule: {args.rule}")
    print(f"Matches forecast: {len(forecastable)} of {len(matches)}"
          + (f"   (skipped {len(matches) - len(forecastable)}: teams with no seed rating)"
             if missing else ""))
    print("\n  Round             n   Exact  score        GoalDiff   Outcome")
    print("  " + "-" * 64)
    for r in ROUND_ORDER:
        if r in res["by_round"]:
            print(_fmt_row(ROUND_LABELS[r], res["by_round"][r]))
    print("  " + "-" * 64)
    print(_fmt_row("Knockout only", res["knockout"]))
    print(_fmt_row("OVERALL", res["overall"]))

    # --- Value decomposition (paper Section 6.4, Table 2) --------------------
    model_pts = res["total_points"]
    fav_21 = _favourite_fixed_points(matches, seed, (2, 1))
    fav_10 = _favourite_fixed_points(matches, seed, (1, 0))
    always_draw = _favourite_fixed_points(matches, seed, None)
    print("\n  Value decomposition (match points)      total     vs. model")
    print("  " + "-" * 52)
    print(f"  Model ({args.rule:<11})                {model_pts:>7}        —")
    print(f"  Favourite, always 2-1                 {fav_21:>7}   {fav_21 - model_pts:>+7}")
    print(f"  Favourite, always 1-0                 {fav_10:>7}   {fav_10 - model_pts:>+7}")
    print(f"  Always 1-1 (rating-free)              {always_draw:>7}   {always_draw - model_pts:>+7}")

    # --- Reporting-rule comparison (paper Section 6.5) -----------------------
    ev_pts = run_backtest(matches, seed, rule="ev_optimal")["total_points"]
    heur_pts = run_backtest(matches, seed, rule="heuristic")["total_points"]
    print("\n  Reporting rule comparison (match points)")
    print("  " + "-" * 52)
    print(f"  EV-optimal (Proposition 1)            {ev_pts:>7}")
    print(f"  2-1 heuristic (Appendix A)            {heur_pts:>7}   {heur_pts - ev_pts:>+7}")
    print()


if __name__ == "__main__":
    main()
