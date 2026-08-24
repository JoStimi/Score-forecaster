"""Loaders for the two CSV inputs: a ratings snapshot and a match record.

Kept deliberately small and dependency-free (standard-library `csv`) so the
data path is as transparent as the model.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# Rounds that use the knockout lambda_tot; everything else is treated as group.
KNOCKOUT_ROUNDS = {"r32", "r16", "qf", "sf", "final", "third"}


@dataclass
class Match:
    """One played match, as recorded in matches.csv."""

    match_id: int
    round: str
    team_home: str
    team_away: str
    home_goals: int
    away_goals: int
    extra_time: bool
    penalties: bool
    host: str | None

    @property
    def stage(self) -> str:
        """'group' or 'knockout' — selects lambda_tot in the goal model."""
        return "knockout" if self.round in KNOCKOUT_ROUNDS else "group"


def _to_bool(value: str) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes", "y")


def load_ratings(path: str | Path | None = None) -> dict[str, float]:
    """Read ratings_seed.csv into a {team: elo} dict."""
    path = Path(path) if path else DATA_DIR / "ratings_seed.csv"
    ratings: dict[str, float] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ratings[row["team"].strip()] = float(row["elo"])
    return ratings


def load_matches(path: str | Path | None = None) -> list[Match]:
    """Read matches.csv into a chronological list of `Match` records."""
    path = Path(path) if path else DATA_DIR / "matches.csv"
    matches: list[Match] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            host = (row.get("host") or "").strip() or None
            matches.append(
                Match(
                    match_id=int(row["match_id"]),
                    round=row["round"].strip(),
                    team_home=row["team_home"].strip(),
                    team_away=row["team_away"].strip(),
                    home_goals=int(row["home_goals"]),
                    away_goals=int(row["away_goals"]),
                    extra_time=_to_bool(row.get("extra_time", "")),
                    penalties=_to_bool(row.get("penalties", "")),
                    host=host,
                )
            )
    matches.sort(key=lambda m: m.match_id)
    return matches
