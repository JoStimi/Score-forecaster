# wc26-score-forecaster

**Predict the exact final score of a football match from two numbers: each team's strength rating.**

This is a clean, transparent implementation of a football forecasting method: it takes an Elo strength rating for each team, converts that into how many goals each side is expected to score, and reports the single most sensible scoreline to bet on. It was built for exact-score prediction pools (like [Scorito](https://www.scorito.com/)), where guessing the precise scoreline — *2–1*, not just "the favourite wins" — scores the most points.

No trained black box, no hidden parameters: every forecast can be reproduced by hand from a ratings table.

## Quickstart

You need [Python 3.10+](https://www.python.org/downloads/). Open a terminal and run these three lines **once** to set it up:

```bash
git clone https://github.com/<your-username>/wc26-score-forecaster.git
cd wc26-score-forecaster
pip install -e .
```

Now forecast any fixture — this is the command you'll actually use:

```bash
python -m wc26forecaster.predict "France" "England"
```

That's it. Swap in any two team names. Not sure of the exact spelling? Run
`python -m wc26forecaster.predict` with no names to list every team it knows.

Here's what that command prints:

```bash
python -m wc26forecaster.predict "France" "England"
```
```
  France  vs  England   (group)
  ==============================================
  ➤  SUBMIT THIS SCORE:   France 1–0 England
     (France to win)

  Model's view of the match:
    France win   43%
    draw         26%
    England win  31%
    expected goals: France 1.47,  England 1.23

  Most likely exact scorelines:
    1–1   12.1%   (draw)
    1–0    9.9%   (France)  ← submitted
    2–1    9.0%   (France)
    ...
  Note: the submitted score is NOT the single most likely cell.
  It is the score that maximises expected pool points.
```

That example is the method's whole point in one screen: the single *most likely* score is 1–1, but the tool submits **1–0 France**, because in an exact-score pool that maximises your expected points. And it ships with a **backtest against the real 2026 World Cup** (all 104 matches) so you can check how often it was right before you trust it.

### Who this is for, and how you'd use it

You're in a prediction pool and have to enter an exact scoreline for each fixture. You run `predict` for each match and submit what it says. That's the practical loop. The 2026 World Cup is bundled as the worked, verifiable example — its results are known, so the backtest can show you the method's real hit rate rather than asking you to take it on faith.

The method itself is **not** specific to 2026. It forecasts any match between two rated teams, so to use it for a future tournament you only swap the ratings file:

```bash
python -m wc26forecaster.predict "Brazil" "Germany" --ratings my_ratings.csv
```

where `my_ratings.csv` is a current `team,elo` snapshot from [eloratings.net](https://www.eloratings.net/). Nothing else changes.

---

## The result, up front

Run against all 104 matches of the 2026 World Cup, seeding from published pre-tournament Elo ratings and updating them round by round:

| Level of correctness | Accuracy | 95% confidence interval |
|---|---:|---|
| **Correct outcome** (win / draw / loss) | **66%** | 57–75% |
| — knockout matches only | **81%** | 65–91% |
| **Correct goal difference** | 26% | — |
| **Exact scoreline** | 11% | 6–18% |

Two honest reads of these numbers:

- **66% outcome accuracy** sits inside the credible published band for out-of-sample tournament forecasting (~63–77%). It does not beat the band, and with 104 matches it *can't* be shown to — the interval is 18 points wide. Headline "we predicted 90% of the World Cup" claims almost always come from testing a model on data it was fitted to; this number is not that.
- **11% exact-score accuracy sounds low, but it is close to the best this kind of model can do.** The model's own probabilities say a typical exact scoreline has only a ~15% chance of occurring. Most exact scores are genuinely unpredictable; the model correctly anticipates its own miss rate. Judged against its own ceiling rather than against 100%, it is doing about as well as it can.

Everything above is produced by the code in this repo, on the data in [`data/`](data/). It is **not** copied from the paper — see [Honesty notes](#honesty-and-the-limits-of-one-tournament) for where it differs and why.

---

## The problem, and why it needs an unusual solution

Most football models answer *"who will win?"* This one answers a harder question: *"what will the exact score be?"* — because that is what an exact-score pool pays for.

That changes the problem in a subtle but important way. In these pools the scoring is **"improper"**: a correct exact score pays a premium over merely getting the result right. When the reward is set up like that, **the best score to *report* is not simply the score the model thinks is most likely.** You have to reason about the payoffs, not just the probabilities. Working out the right thing to report is the intellectually interesting part of this project, and it's handled explicitly (see [stage 3](#stage-3--which-score-to-actually-report)).

This is also why the model reports a **single most-likely scoreline rather than an average.** An "average" scoreline like 1.4–0.8 is unplayable — you can't bet a fraction of a goal, and rounding it is not the same as picking the score most likely to actually happen. The pool rewards hitting a real, discrete result, so the model commits to one.

---

## How it works — three stages

The whole method is three deterministic steps. Each is deliberately simple and inspectable.

### Stage 1 — Elo ratings → "win expectancy"

Every team carries an **Elo rating** (the same idea used in chess): a single number for strength, where a higher number is better and the *gap* between two teams is what matters. We use the [World Football Elo ratings](https://www.eloratings.net/) because, unlike FIFA's ranking points, they are built purely to predict results and have a track record of doing so well — including in World Cup knockouts.

The rating gap is turned into a **win expectancy** between 0 and 1 via the standard Elo curve. A level match gives 0.5; a 400-point favourite gives about 0.91. Host nations (USA, Mexico, Canada in 2026) get a fixed +70-point home bonus before the comparison. After each match, both teams' ratings are nudged toward the actual result — winners rise, losers fall, by more when the win was more emphatic — so that form during the tournament feeds into later forecasts.

**Why Elo?** It compresses "how good is this team" into one honest, updatable number, and the backtest below shows it is where almost all of this method's predictive power actually lives.

### Stage 2 — Win expectancy → expected goals → a grid of scoreline probabilities

A win expectancy alone can't give you a *scoreline*. For that we model each team's goals as a **Poisson distribution** — the standard, well-understood model for "how many rare-ish events happen," which is exactly what goals are. That gives a full grid of probabilities: the chance of 0–0, 1–0, 2–1, and so on.

The clever bit is how the two teams' goal rates are chosen. Rather than fit them to data, we:
1. **Fix the total** number of goals to a historical tournament average (2.6 in groups, 2.7 in knockouts — slightly higher because knockouts can go to extra time), and
2. **Split that total** between the two teams so that the goal model reproduces *exactly* the win expectancy from Stage 1.

There is provably one and only one way to do that split (it's found by simple bisection), so the goal model and the rating never contradict each other. A big favourite gets most of the goal budget (yielding scores like 2–0); an even match splits it (yielding 1–1-ish grids).

**Why Poisson?** It is the simplest model that fits how goals actually behave, and keeping it simple keeps the whole pipeline transparent. We knowingly ignore a small real effect (the two teams' scores are mildly correlated) in exchange for a model you can fully understand — and [we quantify what that simplification costs](#honesty-and-the-limits-of-one-tournament).

### Stage 3 — Which score to *actually* report

Now we have a grid of scoreline probabilities. Which single cell do we submit?

The naive answer — "the most likely one" — is often wrong for this scoring scheme. The single most likely *cell* is frequently 1–1, even when the favourite is clearly more likely to *win* than to draw. Reporting that 1–1 throws away the outcome points you'd expect from backing the favourite.

The rule this repo uses (the **default**) reasons about expected points directly:

> Look at the three candidate scores — the most likely *win* score, the most likely *draw* score, and the most likely *loss* score. Pick the one with the highest expected payoff, given how the pool pays exact hits versus correct outcomes.

Two common-sense rules of thumb fall out of this automatically:
- **Never report a "flashy" score.** Between 2–0 and 3–1 for the same favourite, always report the more likely one. Fancy scorelines cost you and gain you nothing on average.
- **Don't force a draw when a side is favoured.** Because "a team wins" almost always carries more probability than "draw," the rule essentially never reports a draw — it backs a winner and picks that winner's most likely score (usually 1–0 or 2–0).

The repo also includes the alternative **"2–1 heuristic"** (promote a predicted draw to 2–1 for the favourite) so you can compare the two. On the 2026 data they disagree on the "favourite-by-one-goal" matches, and — candidly — the heuristic happened to score higher (see below).

---

## Honesty and the limits of one tournament

The most useful thing this project demonstrates is *where the forecasting power comes from and where it doesn't* — which is more informative than a flattering headline number. The backtest prints two diagnostic tables:

**1. Where do the points come from?** We re-score the tournament replacing the model's clever scoreline with dumb fixed ones:

| Strategy | Match points | vs. model |
|---|---:|---:|
| Model (full pipeline) | 3855 | — |
| Just back the favourite, always say **1–0** | 3900 | +45 |
| Just back the favourite, always say **2–1** | 3960 | +105 |
| Ignore ratings, always say **1–1** | 1095 | −2760 |

Read that carefully: throwing away the entire goal-model layer and blindly saying "favourite wins 1–0" **scored slightly more** than the full model on this tournament. Meanwhile ignoring the ratings and always guessing 1–1 collapses the score. **The one decision that matters is identifying the favourite; the goal distribution and the reporting rule are refinements whose effect is smaller than one tournament's luck.** This mirrors — and slightly overshoots — the paper's own finding that the goal layer adds only a few percent.

**2. Does the "optimal" reporting rule actually win?** Over the whole tournament the expected-value-optimal rule scored 3855; the simpler 2–1 heuristic scored 3975 (+120). The optimal rule is correct *in expectation over many tournaments*, but its edge is a fraction of a point per match — far too small to see against the variance of a single World Cup, where a few 2–1s happening to come in tipped it the other way. **A reporting rule cannot be judged on one tournament in either direction.** Shipping this result rather than hiding it is the point.

### Where this differs from the source paper

The [method paper](#reference) reports 65% outcome / 15% exact and a model that narrowly *beats* the fixed baselines. This code reports 66% / 11% and baselines that narrowly beat the model. The differences are expected and disclosed:
- The paper's original per-round ratings **were never archived**, so its exact figures are not perfectly reproducible by anyone. This repo uses a clean published pre-tournament snapshot and the fully specified update rule — a *from-scratch reproduction*, not a replay of the original record.
- The paper's live record mixed two reporting rules mid-tournament; this repo applies one fixed rule throughout (the paper's own recommended one).
- This repo scores all 104 matches; the paper's record omitted 6 group games.

The qualitative conclusions are identical, which is the meaningful test of a method.

---

## Use it as a library

```python
from wc26forecaster import EloModel, Forecaster

elo = EloModel({"Spain": 2157, "Argentina": 2115})
forecaster = Forecaster(elo, rule="ev_optimal")   # or rule="heuristic"

f = forecaster.predict("Spain", "Argentina", stage="final")
print(f)                     # Forecast(Spain 1-0 Argentina, favourite='Spain', We=0.56)
print(f.scoreline)           # (1, 0)   <- the score to report
print(f.goal_rates)          # (1.48, 1.22)  <- expected goals each
print(f.outcome_probabilities)  # {'W': 0.43, 'D': 0.26, 'L': 0.31}
```

(That example is the real 2026 final, which finished **Spain 1–0 Argentina** after extra time.)

---

## Install and reproduce

Requires Python 3.10+. **The model itself has no third-party dependencies** — it runs on the standard library alone.

```bash
git clone https://github.com/<your-username>/wc26-score-forecaster.git
cd wc26-score-forecaster
pip install -e ".[dev]"      # editable install + pytest for the test suite

python -m wc26forecaster.predict "Spain" "France"   # forecast a fixture (main use)
python -m wc26forecaster.predict                    # list all rated teams
python -m wc26forecaster.backtest                   # reproduce the accuracy tables above
pytest -q                                           # run the test suite
```

`predict` also takes `--stage knockout` (higher extra-time goal total), `--host USA`
(grants the +70 home bonus to a host nation), and `--rule heuristic` (the alternative
2–1 rule). Run `python -m wc26forecaster.predict --help` for everything.

The test suite is worth a look on its own: it checks the method's mathematical claims (the calibration always reproduces the win expectancy; the joint mode is the pair of marginal modes; the reporting rule never forces a draw), so the tests double as executable documentation.

---

## Repository layout

```
src/wc26forecaster/
  elo.py         Stage 1: ratings, win expectancy, between-round updates
  poisson.py     Stage 2: goal model + calibration to the win expectancy
  reporting.py   Stage 3: the expected-value reporting rule (+ the heuristic)
  forecaster.py  the full ratings -> scoreline pipeline (Forecaster.predict)
  predict.py     the "type two teams, get a score" command-line tool
  backtest.py    replay a tournament and score it
  data.py        tiny CSV loaders
data/
  ratings_seed.csv   pre-tournament Elo ratings (eloratings.net, 10 Jun 2026)
  matches.csv        all 104 WC2026 results, cross-checked against 2+ sources
tests/               unit tests that verify the method's mathematical facts
examples/            a runnable single-match demo
```

## Data provenance

- **Ratings** — World Football Elo ratings from [eloratings.net](https://www.eloratings.net/2026_World_Cup), pre-tournament snapshot (10 June 2026). This is the scale the method is defined on; FIFA points and other "Elo" scales are deliberately not mixed in.
- **Results** — all 104 matches, taken from Wikipedia's tournament articles and cross-checked against at least one other source (olympics.com, ESPN, FIFA) for every knockout game. Penalty-shootout matches record the level 120-minute score with a `penalties` flag (a shootout counts as a draw for rating purposes, since the recorded score is level).

## Limitations

Stated plainly, following the paper:
- **One tournament is a small sample.** Round-level figures have very wide, overlapping intervals; only the aggregate rows are precise, and even those span ~18 points.
- **Independent goals is a known simplification.** Real match scores are mildly negatively correlated; modelling that (Dixon–Coles or bivariate Poisson) would improve fit slightly, especially for draws. It's the natural next extension.
- **Fixed total goals.** The 2.6/2.7 assumption ignores match-specific variation; the 2026 tournament actually ran a little high (≈3.0 goals/match), though not by a statistically established margin.
- **No market benchmark.** The method is calibrated to itself and competitive with published models, but has not been compared against bookmaker odds — the standard external yardstick.

## Reference

Method and analysis: J. Steimes, *A Calibrated Elo-Poisson Method for Tournament Score Forecasting, and a Decision Rule for Reporting Under an Exact-Score Bonus.* This repository is the reference implementation.

## License

[MIT](LICENSE).
