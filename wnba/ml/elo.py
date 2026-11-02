"""Elo ratings for WNBA teams.

Elo is a strong, cheap baseline: it updates game by game, needs nothing but
results, and is naturally symmetric. It also doubles as the sanity check for
the full model -- if the box-score features cannot beat Elo plus home court,
they are not earning their place.

Ratings are produced strictly chronologically, and the rating attached to a
game is the one computed BEFORE that game was played, so nothing leaks.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import pandas as pd

INITIAL_RATING = 1500.0
K_FACTOR = 20.0
# ~70 Elo points is the standard home edge; the WNBA home win rate sits a
# little above the NBA's, and this is re-fit implicitly by the logistic layer.
HOME_ADVANTAGE = 70.0
# Carry ratings across seasons but pull them back toward the mean: rosters churn.
# Every team starts a season with this flat quarter. Its roster is only known from its first box
# score (features.returning_shares), which belongs to that game: a returning starter hurt for game 1
# is absent from it. So after a team's first game its pull moves to LOST_MINUTES_PULL x the share of
# last season's minutes it lost. Re-chosen before each season from the seasons before it, this form
# beat the flat pull on 2022-2026, most of all in games 1-5; 0.75 was the choice before 2026.
SEASON_REGRESSION = 0.25
LOST_MINUTES_PULL = 0.75
# The 2020 season was played entirely at IMG Academy with no crowds, so no
# team actually had home court even though the schedule labels one.
NEUTRAL_SEASONS = {2020}


def expected_score(rating: float, opponent_rating: float) -> float:
    """Probability `rating` beats `opponent_rating` (home edge already applied)."""
    return 1.0 / (1.0 + 10.0 ** ((opponent_rating - rating) / 400.0))


def _mov_multiplier(margin: int, rating_diff: float) -> float:
    """FiveThirtyEight-style margin-of-victory multiplier.

    Blowouts move ratings more than one-point games, but the denominator damps
    the effect for teams that were already heavy favourites, which stops good
    teams from running away with the rating.
    """
    return ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * rating_diff)


def _regress(ratings: Dict[int, float], season_regression: float) -> Dict[int, float]:
    """New season: pull every rating toward the league mean by the flat amount."""
    return {team: rating * (1.0 - season_regression) + INITIAL_RATING * season_regression
            for team, rating in ratings.items()}


def _corrections(ratings: Dict[int, float], season: int, season_regression: float,
                 returning: Optional[Mapping[Tuple[int, int], float]]) -> Dict[int, float]:
    """Per team, what moves its flat pull to the pull its lost minutes call for, from its rating
    at the end of last season. Added after the team's first game of the season."""
    out = {}
    for team, end in ratings.items():
        share = None if returning is None else returning.get((season, team))
        if share is not None:
            out[team] = (season_regression - LOST_MINUTES_PULL * (1.0 - share)) * (end - INITIAL_RATING)
    return out


def _walk(
    games: pd.DataFrame, k: float, home_advantage: float, season_regression: float,
    returning: Optional[Mapping[Tuple[int, int], float]] = None,
) -> Tuple[List[dict], Dict[int, float]]:
    """Walk games in date order: (pre-game records, ratings after the last game)."""
    games = games.sort_values(["date", "game_key"]).reset_index(drop=True)

    ratings: Dict[int, float] = {}
    records: List[dict] = []
    current_season: int | None = None
    pending: Dict[int, float] = {}

    for row in games.itertuples(index=False):
        if current_season is not None and row.season != current_season:
            pending = _corrections(ratings, row.season, season_regression, returning)
            ratings = _regress(ratings, season_regression)
        current_season = row.season

        home = ratings.setdefault(row.home_team_id, INITIAL_RATING)
        away = ratings.setdefault(row.away_team_id, INITIAL_RATING)

        records.append({
            "game_key": row.game_key,
            "home_elo_pre": home,
            "away_elo_pre": away,
        })

        # Update using the rating the home team effectively plays at.
        home_effective = home + (0.0 if row.season in NEUTRAL_SEASONS else home_advantage)
        expected_home = expected_score(home_effective, away)
        actual_home = 1.0 if row.home_won else 0.0

        margin = int(row.home_pts) - int(row.away_pts)
        # Rating gap from the winner's perspective, per 538's formulation.
        winner_diff = (home_effective - away) if margin > 0 else (away - home_effective)
        multiplier = _mov_multiplier(margin, winner_diff)

        change = k * multiplier * (actual_home - expected_home)
        ratings[row.home_team_id] = home + change
        ratings[row.away_team_id] = away - change
        for team in (row.home_team_id, row.away_team_id):
            if team in pending:
                ratings[team] += pending.pop(team)

    return records, ratings


def compute_elo(
    games: pd.DataFrame,
    k: float = K_FACTOR,
    home_advantage: float = HOME_ADVANTAGE,
    season_regression: float = SEASON_REGRESSION,
    returning: Optional[Mapping[Tuple[int, int], float]] = None,
) -> pd.DataFrame:
    """Walk games in date order and return pre-game Elo for both sides.

    Args:
        games: one row per GAME (not per team-game) with columns
            game_key, date, season, home_team_id, away_team_id,
            home_pts, away_pts, home_won.
        returning: {(season, team id): share of last season's minutes returning}.

    Returns:
        DataFrame keyed by game_key with home_elo_pre / away_elo_pre, i.e.
        each team's rating going into that game.
    """
    records, _ = _walk(games, k, home_advantage, season_regression, returning)
    return pd.DataFrame.from_records(records)


def final_ratings(
    games: pd.DataFrame,
    for_season: Optional[int] = None,
    k: float = K_FACTOR,
    home_advantage: float = HOME_ADVANTAGE,
    season_regression: float = SEASON_REGRESSION,
    returning: Optional[Mapping[Tuple[int, int], float]] = None,
) -> Dict[int, float]:
    """Ratings after every game in `games` -- used to predict upcoming games.

    `for_season` is the season of the game being predicted. If it is later than
    the last game's season, the flat pull compute_elo applies at a season change
    is applied here too, once, however long the gap. Rosters are not known yet.
    """
    _, ratings = _walk(games, k, home_advantage, season_regression, returning)
    if for_season is not None and for_season > games["season"].max():
        return _regress(ratings, season_regression)
    return ratings
