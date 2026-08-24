"""Elo rating engine (paper Sections 3.2 and 3.7).

The whole forecaster rests on one number per team: a World Football Elo rating
on the eloratings.net scale. This module turns a pair of ratings into a *win
expectancy* and updates the ratings after each match. Nothing here is fitted or
learned from data beyond the small set of constants the paper fixes; every value
below is quoted from the paper so a reader can check it by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --- Tournament-level constants (paper Sections 3.2, 3.7) --------------------

HOME_ADVANTAGE = 70
"""Rating points added to a genuine host/home side before comparison (h in 3.2).

Applied ONLY to true hosts (World Cup 2026: USA, Mexico, Canada), never to a
nominal 'home' team in a neutral-venue knockout. Some authors use 100; the
paper flags sensitivity to this choice as a stated limitation."""

K_WORLD_CUP = 60
"""Elo step size K, the conventional World Cup match weight (3.7)."""


def expected_score(rating_diff: float) -> float:
    """Elo win *expectancy* from a rating difference (paper eq. 1).

    Note this is an expected score, NOT a win probability: it equals
    P(win) + 1/2 * P(draw). A 400-point edge gives ~0.91; a level tie gives 0.5.
    """
    return 1.0 / (1.0 + 10.0 ** (-rating_diff / 400.0))


def goal_difference_multiplier(goal_diff: int) -> float:
    """Margin-of-victory multiplier G (paper eq. 7).

    Decisive results move ratings more. |GD| <= 1 -> 1.0; |GD| == 2 -> 1.5;
    |GD| >= 3 -> (11 + |GD|) / 8.
    """
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8.0


@dataclass
class EloModel:
    """A mutable table of team ratings with the paper's update rule.

    Ratings start from a published eloratings.net snapshot and are refreshed
    after every match so that in-tournament form is carried forward (3.7).
    """

    ratings: dict[str, float] = field(default_factory=dict)
    home_advantage: float = HOME_ADVANTAGE
    k_factor: float = K_WORLD_CUP

    def effective_rating(self, team: str, host: str | None = None) -> float:
        """Rating including the host bonus if this team is the host (3.2)."""
        rating = self.ratings[team]
        if host is not None and team == host:
            rating += self.home_advantage
        return rating

    def win_expectancy(self, team_a: str, team_b: str, host: str | None = None) -> float:
        """Win expectancy of `team_a` against `team_b` (paper eq. 1)."""
        diff = self.effective_rating(team_a, host) - self.effective_rating(team_b, host)
        return expected_score(diff)

    def update(
        self,
        team_a: str,
        team_b: str,
        goals_a: int,
        goals_b: int,
        host: str | None = None,
        penalties: bool = False,
    ) -> None:
        """Apply the between-round Elo update for a played match (eqs. 6-7).

        `goals_a`/`goals_b` are the RECORDED score (after extra time in
        knockouts). A penalty-shootout win counts as a draw for rating purposes,
        because the recorded 120-minute score is level. Rating is conserved: the
        two teams move by equal and opposite amounts.
        """
        we_a = self.win_expectancy(team_a, team_b, host)

        if penalties or goals_a == goals_b:
            realised = 0.5  # draw (a shootout leaves the recorded score level)
        elif goals_a > goals_b:
            realised = 1.0
        else:
            realised = 0.0

        delta = self.k_factor * goal_difference_multiplier(goals_a - goals_b) * (realised - we_a)
        self.ratings[team_a] += delta
        self.ratings[team_b] -= delta

    def copy(self) -> "EloModel":
        """A deep-ish copy so a backtest can replay without mutating the seed."""
        return EloModel(dict(self.ratings), self.home_advantage, self.k_factor)
