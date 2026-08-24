"""Command-line tool: type two teams, get the scoreline to submit.

This is the practical, user-facing entry point. Everything else in the package
supports this one action: given a fixture, what single scoreline maximises your
expected points in an exact-score pool?

    python -m wc26forecaster.predict "Spain" "France"
    python -m wc26forecaster.predict "USA" "England" --stage knockout --host USA

The team names must exist in data/ratings_seed.csv (run with no teams to list
them). To forecast a different tournament, swap in a different ratings file with
--ratings.
"""

from __future__ import annotations

import argparse
import difflib

from .data import load_ratings
from .elo import EloModel
from .forecaster import Forecaster
from .reporting import outcome_of


def _resolve_team(name: str, ratings: dict[str, float]) -> str:
    """Match a typed name to a rated team, tolerating case and near-misses."""
    if name in ratings:
        return name
    lower = {t.lower(): t for t in ratings}
    if name.lower() in lower:
        return lower[name.lower()]
    suggestions = difflib.get_close_matches(name, list(ratings), n=3, cutoff=0.5)
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    raise SystemExit(f'Team "{name}" is not in the ratings file.{hint}\n'
                     f"Run without team names to list all rated teams.")


def _top_scorelines(matrix: list[list[float]], n: int = 5) -> list[tuple[int, int, float]]:
    cells = [(i, j, matrix[i][j]) for i in range(len(matrix)) for j in range(len(matrix))]
    cells.sort(key=lambda c: c[2], reverse=True)
    return cells[:n]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forecast the scoreline to submit for a single match.")
    parser.add_argument("team_a", nargs="?", help="Home / first team")
    parser.add_argument("team_b", nargs="?", help="Away / second team")
    parser.add_argument("--stage", choices=["group", "knockout"], default="group",
                        help="group uses 2.6 total goals, knockout 2.7 (default: group)")
    parser.add_argument("--host", default=None,
                        help="Name of the host team playing at home (gets +70), if any")
    parser.add_argument("--rule", choices=["ev_optimal", "heuristic"], default="ev_optimal")
    parser.add_argument("--ratings", default=None, help="Path to a ratings CSV")
    args = parser.parse_args()

    ratings = load_ratings(args.ratings)

    if not args.team_a or not args.team_b:
        print("Available teams:\n")
        for t in sorted(ratings, key=lambda x: ratings[x], reverse=True):
            print(f"  {t:<26} {ratings[t]:>6.0f}")
        print('\nUsage: python -m wc26forecaster.predict "Spain" "France"')
        return

    team_a = _resolve_team(args.team_a, ratings)
    team_b = _resolve_team(args.team_b, ratings)
    host = _resolve_team(args.host, ratings) if args.host else None

    f = Forecaster(EloModel(ratings), rule=args.rule).predict(
        team_a, team_b, stage=args.stage, host=host)

    i, j = f.scoreline
    p = f.outcome_probabilities
    winner_line = "draw" if i == j else f"{f.favourite} to win"

    print()
    print(f"  {team_a}  vs  {team_b}   ({args.stage})")
    print("  " + "=" * 46)
    print(f"  ➤  SUBMIT THIS SCORE:   {team_a} {i}–{j} {team_b}")
    print(f"     ({winner_line})")
    print()
    print("  Model's view of the match:")
    print(f"    {team_a} win   {p['W']:.0%}")
    print(f"    draw         {p['D']:.0%}")
    print(f"    {team_b} win   {p['L']:.0%}")
    print(f"    expected goals: {team_a} {f.goal_rates[0]:.2f},  {team_b} {f.goal_rates[1]:.2f}")
    print()
    print("  Most likely exact scorelines:")
    # Rebuild the matrix for the top-N display (cheap; keeps predict() output lean).
    from .poisson import calibrate_rates, lambda_for_stage, scoreline_matrix
    mu, nu = calibrate_rates(f.win_expectancy, lambda_for_stage(args.stage))
    matrix = scoreline_matrix(mu, nu)
    for si, sj, prob in _top_scorelines(matrix):
        chosen = "  ← submitted" if (si, sj) == (i, j) else ""
        outcome = {"W": team_a, "D": "draw", "L": team_b}[outcome_of(si, sj)]
        print(f"    {si}–{sj}   {prob:>5.1%}   ({outcome}){chosen}")
    print()
    if args.rule == "ev_optimal" and f.scoreline != _top_scorelines(matrix)[0][:2]:
        print("  Note: the submitted score is NOT the single most likely cell above.")
        print("  It is the score that maximises expected pool points — see the README's")
        print("  'Which score to actually report' section for why.")
        print()


if __name__ == "__main__":
    main()
