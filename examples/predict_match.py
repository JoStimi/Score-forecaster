"""Forecast a single match end-to-end and show every intermediate quantity.

Run:  python examples/predict_match.py
(Uses the seed ratings in data/ratings_seed.csv if present, otherwise a small
built-in table so the demo always runs.)
"""

from wc26forecaster import EloModel, Forecaster

try:
    from wc26forecaster.data import load_ratings

    ratings = load_ratings()
except Exception:  # data file not present yet — fall back to a tiny table
    ratings = {"Spain": 2160, "Argentina": 2114, "France": 2062, "Morocco": 1850}

elo = EloModel(ratings)
forecaster = Forecaster(elo, rule="ev_optimal")

fixtures = [
    ("Spain", "Argentina", "final", None),
    ("Argentina", "France", "sf", None),
    ("France", "Morocco", "group", None),
]

print(f"{'Match':<28} {'We':>5}  {'goal rates (mu,nu)':>20}  {'report':>8}  favourite")
print("-" * 78)
for a, b, stage, host in fixtures:
    if a not in ratings or b not in ratings:
        continue
    f = forecaster.predict(a, b, stage=stage, host=host)
    mu, nu = f.goal_rates
    i, j = f.scoreline
    print(
        f"{a + ' v ' + b:<28} {f.win_expectancy:>5.2f}  "
        f"{f'({mu:.2f}, {nu:.2f})':>20}  {f'{i}-{j}':>8}  {f.favourite}"
    )
