"""Who plays how much: appearance-weighted minutes and the playoff rotation.

Shared by the props projections (wnba.ml.props) and the injury adjustment of
the winner model (wnba.ml.predict.missing_share).

Two corrections to naive "average minutes":

1. Appearance weighting. A player's minutes are averaged over the games she
   PLAYED, then weighted by how often she appeared in the team's recent games.
   Without this, garbage-time players who show up in 3 of 10 games take a full
   slice of the 200 team minutes and starters come out ~10% low.

2. Playoff rotation. Rotations shorten in the playoffs. Measured on 64
   team-playoff runs (2018-2025), minutes per game in the playoffs vs the last
   10 regular-season games, by regular-season rotation rank:

       rank   1     2     3     4     5     6     7     8     9     10
       mult  1.06  1.08  1.06  1.00  1.07  1.00  0.91  0.82  0.65  0.76

   Smoothed below to be non-increasing down the rotation. Once a team has
   PLAYOFF_MIN_GAMES playoff games, its own playoff minutes are used instead.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import pandas as pd
from wnba.dates import current_season, us_today

RECENT_TEAM_GAMES = 10
PLAYOFF_MIN_GAMES = 3
MINUTES_HALFLIFE = 5
PLAYOFF_SEASON_TYPE = 3

PLAYOFF_ROTATION_MULT = {1: 1.07, 2: 1.07, 3: 1.07, 4: 1.03, 5: 1.03, 6: 1.00,
                         7: 0.91, 8: 0.82}
PLAYOFF_DEEP_BENCH_MULT = 0.70      # rank 9 and below


# Last regular-season day, as an override per season. Needed because postseason
# box scores reach the data a day or more after the games, so "any playoff rows
# yet?" is still False when predicting game 2. Add a season's date once known;
# without one, the end comes from the data once its playoff rows are in.
REGULAR_SEASON_END = {2026: date(2026, 9, 24)}


def regular_season_end(season: int, player_logs: Optional[pd.DataFrame] = None) -> Optional[date]:
    """The season's last regular-season day: the override, else the last regular
    date in the data once its playoffs have started. Before that, the last date
    in the data is only the latest game, so the end is unknown (None)."""
    if season in REGULAR_SEASON_END:
        return REGULAR_SEASON_END[season]
    if player_logs is None:
        return None
    rows = player_logs[player_logs["season"] == season]
    regular = rows[rows["season_type"] != PLAYOFF_SEASON_TYPE]
    if regular.empty or len(regular) == len(rows):
        return None
    return pd.to_datetime(regular["date"]).max().date()


def is_postseason(game_date: Optional[date] = None,
                  player_logs: Optional[pd.DataFrame] = None) -> bool:
    """True for a game after its own season's last regular-season day, or once
    that season has playoff rows dated on or before the game. `player_logs`
    needs columns season, season_type and date."""
    d = game_date or us_today()
    season = current_season(d)
    if player_logs is not None:
        missing = {"season", "season_type", "date"} - set(player_logs.columns)
        if missing:
            raise ValueError(f"is_postseason: player logs are missing {sorted(missing)}")
    end = regular_season_end(season, player_logs)
    if end is not None and d > end:
        return True
    if player_logs is None:
        return False
    playoff = player_logs[(player_logs["season"] == season)
                          & (player_logs["season_type"] == PLAYOFF_SEASON_TYPE)]
    return bool((pd.to_datetime(playoff["date"]) <= pd.Timestamp(d)).any())


def rotation_minutes(team_logs: pd.DataFrame, playoff: bool) -> pd.DataFrame:
    """Per player: P(appears), minutes if she plays, and expected minutes.

    team_logs: one team's player rows for the current season, minutes > 0,
    with columns date, athlete_id, minutes, season_type.
    Returns a frame indexed by athlete_id with p_appear, min_if_play,
    expected (= p_appear * min_if_play) and basis.
    """
    t = team_logs.sort_values("date")
    playoff_dates = sorted(t.loc[t["season_type"] == PLAYOFF_SEASON_TYPE, "date"].unique())
    use_playoff_games = playoff and len(playoff_dates) >= PLAYOFF_MIN_GAMES
    dates = (playoff_dates if use_playoff_games else sorted(t["date"].unique()))[-RECENT_TEAM_GAMES:]
    window = t[t["date"].isin(dates)]

    g = window.groupby("athlete_id")
    out = pd.DataFrame({
        "p_appear": g.size() / len(dates),
        "min_if_play": g["minutes"].apply(
            lambda s: s.ewm(halflife=MINUTES_HALFLIFE).mean().iloc[-1]),
    })
    out["expected"] = out["p_appear"] * out["min_if_play"]
    out["basis"] = "playoff games" if use_playoff_games else "recent games"

    if playoff and not use_playoff_games:
        rank = out["expected"].rank(ascending=False, method="first").astype(int)
        mult = rank.map(lambda r: PLAYOFF_ROTATION_MULT.get(r, PLAYOFF_DEEP_BENCH_MULT))
        out["min_if_play"] *= mult
        out["expected"] *= mult
        out["basis"] = "recent games x playoff rotation"
    return out


# Finished by-team-season results, keyed by the rows' content, so a replay refitting for each
# game date does not redo seasons that have not changed. New content is simply a new key.
_TEAM_SEASON_CACHE: dict = {}


def _team_season_minutes(group: pd.DataFrame) -> pd.Series:
    # The raw bytes depend on row order, as the stored values do.
    hashed = pd.util.hash_pandas_object(group[["date", "athlete_id", "minutes", "season_type"]], index=False)
    key = (hashed.to_numpy().tobytes(), group["season"].iloc[0])
    if key not in _TEAM_SEASON_CACHE:
        out = pd.Series(float("nan"), index=group.index, dtype=float)
        dates = pd.to_datetime(group["date"])
        for day in sorted(dates.unique())[1:]:
            today = pd.Timestamp(day)
            rotation = rotation_minutes(group[dates < today], is_postseason(today.date(), group))
            playing = group[dates == today]
            out.loc[playing.index] = playing["athlete_id"].map(rotation["min_if_play"]).to_numpy(dtype=float)
        _TEAM_SEASON_CACHE[key] = out.to_numpy()
    return pd.Series(_TEAM_SEASON_CACHE[key], index=group.index, dtype=float)


def training_minutes(rows: pd.DataFrame) -> pd.Series:
    """Minutes-if-she-plays for each past player-game: what rotation_minutes said from the
    team's earlier games that season, with the playoff rotation on playoff dates. The one
    definition for training rows and live projections. Empty for a season's first team
    game and for a player new to the team, whom the rotation does not know yet.
    """
    out = pd.Series(float("nan"), index=rows.index, dtype=float)
    for _, group in rows.groupby(["team_id", "season"], sort=False):
        out.loc[group.index] = _team_season_minutes(group)
    return out
