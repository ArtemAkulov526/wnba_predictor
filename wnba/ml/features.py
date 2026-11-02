"""Feature engineering for the WNBA model.

Design rules, all of which the previous version broke:

1. Every feature is computed from games played STRICTLY BEFORE the game being
   predicted. Season aggregates are never used as features -- a season average
   contains the result you are trying to predict.
2. Rolling windows are computed inside `groupby(team)` with shift-then-roll,
   so a team's window never absorbs another team's games.
3. Rates are pace-adjusted (per 100 possessions). Raw per-game totals conflate
   playing fast with playing well.
4. The model sees DIFFERENCES (home minus away). Swapping the two teams
   negates every feature, so P(A beats B) == 1 - P(B beats A) by construction.
"""
from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from wnba.dates import current_season, us_today
from wnba.ml import elo

NEUTRAL_SEASONS = elo.NEUTRAL_SEASONS

LONG_WINDOW = 20    # stable measure of team quality
SHORT_WINDOW = 5    # recent form
MIN_PERIODS = 3     # below this a rolling value is too noisy to trust

BOX = ["fg", "fga", "fg3", "fg3a", "ft", "fta",
       "orb", "trb", "ast", "stl", "blk", "tov", "pf"]


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_game_logs(db: Session) -> pd.DataFrame:
    """Per-team-game box scores, one row per team per game."""
    cols = ", ".join(
        ["id", "team_id", "opponent_id", "season", "date", "game_num",
         "is_home", "won", "pts", "opp_pts"]
        + BOX + [f"opp_{c}" for c in BOX]
    )
    df = pd.read_sql(f"SELECT {cols} FROM game_logs", db.bind)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["team_id", "date"]).reset_index(drop=True)


def load_teams(db: Session) -> pd.DataFrame:
    return pd.read_sql("SELECT id, name, abbreviation FROM teams", db.bind)


# --------------------------------------------------------------------------
# per-game efficiency metrics  (improvement #2: pace adjustment)
# --------------------------------------------------------------------------
def add_efficiency_metrics(logs: pd.DataFrame) -> pd.DataFrame:
    """Turn raw box score counts into pace-independent rates.

    Possessions use the standard estimator
        POSS = FGA - ORB + TOV + 0.44 * FTA
    and the two teams' estimates are averaged, since both played the same
    number of possessions in reality.
    """
    df = logs.copy()

    team_poss = df["fga"] - df["orb"] + df["tov"] + 0.44 * df["fta"]
    opp_poss = df["opp_fga"] - df["opp_orb"] + df["opp_tov"] + 0.44 * df["opp_fta"]
    poss = (team_poss + opp_poss) / 2.0
    poss = poss.replace(0, np.nan)

    df["possessions"] = poss
    df["off_rtg"] = 100.0 * df["pts"] / poss
    df["def_rtg"] = 100.0 * df["opp_pts"] / poss
    df["net_rtg"] = df["off_rtg"] - df["def_rtg"]
    df["pace"] = poss

    # Four factors, for and against.
    df["efg"] = (df["fg"] + 0.5 * df["fg3"]) / df["fga"].replace(0, np.nan)
    df["opp_efg"] = (df["opp_fg"] + 0.5 * df["opp_fg3"]) / df["opp_fga"].replace(0, np.nan)
    df["tov_pct"] = df["tov"] / poss
    df["opp_tov_pct"] = df["opp_tov"] / poss

    team_drb = df["trb"] - df["orb"]
    opp_drb = df["opp_trb"] - df["opp_orb"]
    df["orb_pct"] = df["orb"] / (df["orb"] + opp_drb).replace(0, np.nan)
    df["drb_pct"] = team_drb / (team_drb + df["opp_orb"]).replace(0, np.nan)

    df["ft_rate"] = df["ft"] / df["fga"].replace(0, np.nan)
    df["opp_ft_rate"] = df["opp_ft"] / df["opp_fga"].replace(0, np.nan)

    df["margin"] = df["pts"] - df["opp_pts"]
    return df


# Metrics that get rolled into "form" features.
ROLL_METRICS = [
    "off_rtg", "def_rtg", "efg", "opp_efg", "tov_pct", "opp_tov_pct",
    "orb_pct", "drb_pct", "ft_rate", "opp_ft_rate", "pace",
]


def add_rolling_features(
    logs: pd.DataFrame,
    long_window: int = LONG_WINDOW,
    short_window: int = SHORT_WINDOW,
) -> pd.DataFrame:
    """Trailing averages per team, excluding the current game.

    shift(1) BEFORE rolling(): the current game must not be in its own
    feature window, and the shift has to happen inside the group or a team's
    first rows absorb the previous team's games.
    """
    df = logs.sort_values(["team_id", "date"]).copy()
    grouped = df.groupby("team_id", sort=False)

    for metric in ROLL_METRICS:
        df[f"r_{metric}"] = grouped[metric].transform(
            lambda s: s.shift(1).rolling(long_window, min_periods=MIN_PERIODS).mean())

    # Recent form: short window on net rating only, to limit dimensionality.
    df["r_net_rtg_short"] = grouped["net_rtg"].transform(
        lambda s: s.shift(1).rolling(short_window, min_periods=2).mean())

    # Experience so far, used to damp unreliable early-season windows.
    df["games_played"] = grouped.cumcount()
    return df


# --------------------------------------------------------------------------
# rest and schedule  (improvement #4)
# --------------------------------------------------------------------------
def add_rest_features(logs: pd.DataFrame) -> pd.DataFrame:
    """Days off, back-to-backs and recent workload -- free from the dates."""
    df = logs.sort_values(["team_id", "date"]).copy()
    grouped = df.groupby("team_id", sort=False)

    prev_date = grouped["date"].shift(1)
    rest = (df["date"] - prev_date).dt.days
    # First game of a season: treat as fully rested rather than missing.
    df["rest_days"] = rest.clip(upper=7).fillna(7)
    df["is_b2b"] = (rest <= 1).fillna(False).astype(int)

    counts = []
    for _, group in df.groupby("team_id", sort=False):
        group = group.sort_values("date")
        ones = pd.Series(1.0, index=pd.DatetimeIndex(group["date"]))
        rolled = ones.rolling("7D").sum().to_numpy() - 1.0  # exclude current game
        counts.append(pd.Series(rolled, index=group.index))
    df["games_last_7"] = pd.concat(counts).reindex(df.index).fillna(0.0)
    return df


# --------------------------------------------------------------------------
# game-level table (one row per real game, home perspective)
# --------------------------------------------------------------------------
def build_game_table(logs: pd.DataFrame) -> pd.DataFrame:
    """Collapse the mirrored team-game rows into one row per game.

    Each real game is stored twice (once per team). Keeping both would put the
    same game in several CV folds, which silently inflates every score.
    """
    logs = logs.copy()
    home_id = np.where(logs["is_home"], logs["team_id"], logs["opponent_id"])
    away_id = np.where(logs["is_home"], logs["opponent_id"], logs["team_id"])
    logs["game_key"] = (
        logs["date"].dt.strftime("%Y%m%d") + "_"
        + pd.Series(home_id, index=logs.index).astype(str) + "_"
        + pd.Series(away_id, index=logs.index).astype(str)
    )

    feature_cols = ([f"r_{m}" for m in ROLL_METRICS]
                    + ["r_net_rtg_short", "games_played",
                       "rest_days", "is_b2b", "games_last_7"])

    home = logs[logs["is_home"]].copy()
    away = logs[~logs["is_home"]].copy()

    keep_home = ["game_key", "date", "season", "team_id", "opponent_id",
                 "pts", "opp_pts", "won"] + feature_cols
    home = home[keep_home].rename(
        columns={"team_id": "home_team_id", "opponent_id": "away_team_id",
                 "pts": "home_pts", "opp_pts": "away_pts", "won": "home_won",
                 **{c: f"home_{c}" for c in feature_cols}})

    away = away[["game_key"] + feature_cols].rename(
        columns={c: f"away_{c}" for c in feature_cols})

    games = home.merge(away, on="game_key", how="inner", validate="one_to_one")
    return games.sort_values(["date", "game_key"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# availability, reconstructed from player box scores
# --------------------------------------------------------------------------
AVAILABILITY_WINDOW = 10   # games of recent usage used to weight an absence


def load_player_logs(db: Session) -> pd.DataFrame:
    df = pd.read_sql(
        "SELECT team_id, season, date, athlete_id, minutes FROM player_game_logs",
        db.bind)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0.0)
    return df


def _last_teams(player_logs: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    """Per season: the team each player last appeared for, strictly before each date."""
    played = player_logs[player_logs["minutes"] > 0]
    return {season: rows.pivot_table(index="date", columns="athlete_id", values="team_id", aggfunc="last")
                        .reindex(sorted(player_logs.loc[player_logs["season"] == season, "date"].unique()))
                        .ffill().shift(1)
            for season, rows in played.groupby("season", sort=False)}


def _moved(last_team: Dict[int, pd.DataFrame], season: int, team_id: int, panel: pd.DataFrame) -> pd.DataFrame:
    """Who has already appeared for another team this season, before each game."""
    if season not in last_team:                 # nobody played: no one can have moved
        return pd.DataFrame(False, index=panel.index, columns=panel.columns)
    before = last_team[season].reindex(index=panel.index, columns=panel.columns)
    return before.notna() & (before != team_id)


def compute_availability(
    player_logs: pd.DataFrame, window: int = AVAILABILITY_WINDOW
) -> pd.DataFrame:
    """Share of a team's normal minutes that was missing for each game.

    For every team-game we ask: which players would we have expected to play,
    based on their minutes share over the team's previous `window` games, and
    how much of that expected share actually did not take the floor?

    The expectation is built with shift-then-roll inside the team AND season, so
    a game never contributes to its own availability figure, and a player who
    left in the off-season is not "missing" from her old team. A season's first
    game has no history, so its out_share is 0 by construction. A player traded
    during a season stops counting once she has appeared for another team before
    the game (known by then, so no look-ahead).

    Returns one row per (team_id, date) with `out_share` in 0..1.
    """
    required = {"team_id", "season", "date", "athlete_id", "minutes"}
    missing_cols = required - set(player_logs.columns)
    if missing_cols:
        raise ValueError(f"compute_availability: player logs are missing {sorted(missing_cols)}")
    if player_logs.empty:
        return pd.DataFrame(columns=["team_id", "date", "out_share"])

    last_team = _last_teams(player_logs)
    records = []
    for (team_id, season), group in player_logs.groupby(["team_id", "season"], sort=False):
        # Dense games x players grid; absent from a box score means 0 minutes.
        panel = (group.pivot_table(index="date", columns="athlete_id",
                                   values="minutes", aggfunc="sum")
                      .sort_index().fillna(0.0))
        if panel.empty:
            continue

        team_minutes = panel.sum(axis=1).replace(0, np.nan)
        share = panel.div(team_minutes, axis=0).fillna(0.0)

        expected = share.shift(1).rolling(window, min_periods=1).mean()
        missing = (panel <= 0) & expected.notna() & ~_moved(last_team, season, team_id, panel)
        out_share = (expected.where(missing, 0.0)).sum(axis=1)

        records.append(pd.DataFrame({
            "team_id": team_id,
            "date": panel.index,
            "out_share": out_share.to_numpy(),
        }))

    return pd.concat(records, ignore_index=True)


def returning_shares(player_logs: pd.DataFrame) -> Dict[Tuple[int, int], float]:
    """{(season, team id): share of the team's minutes last season held by players on its
    roster now}. The roster is the names in its first box score of the season, including
    those who sat. A returning player absent from that box counts as lost, even if back for
    game 2: later appearances would look ahead, and only a preseason roster source would fix
    it. Nothing for a team with no last season."""
    played = player_logs[player_logs["minutes"] > 0]
    minutes = played.groupby(["season", "team_id", "athlete_id"])["minutes"].sum()
    shares: Dict[Tuple[int, int], float] = {}
    for (season, team), rows in player_logs.groupby(["season", "team_id"], sort=False):
        if (season - 1, team) not in minutes.index.droplevel("athlete_id"):
            continue
        last = minutes.loc[(season - 1, team)]
        roster = rows.loc[rows["date"] == rows["date"].min(), "athlete_id"]
        shares[(season, team)] = float(last[last.index.isin(roster)].sum() / last.sum())
    return shares


QUALITY_SHRINK_MINUTES = 200.0   # a player's rate counts for half after this many minutes
QUALITY_WEIGHT_CAP = 3.0


def game_impact(rows: pd.DataFrame) -> pd.Series:
    """A box-score measure of one player's game (Hollinger's game score)."""
    return (rows["pts"] + 0.4 * rows["fgm"] - 0.7 * rows["fga"] - 0.4 * (rows["fta"] - rows["ftm"])
            + 0.7 * rows["orb"] + 0.3 * rows["drb"] + rows["stl"] + 0.7 * rows["ast"]
            + 0.7 * rows["blk"] - 0.4 * rows["pf"] - rows["tov"])


def load_player_impact(db: Session) -> pd.DataFrame:
    """Player rows with `impact`, for the quality-weighted availability."""
    df = pd.read_sql(
        "SELECT team_id, season, date, athlete_id, minutes, pts, fgm, fga, ftm, fta, orb, drb, "
        "stl, ast, blk, pf, tov FROM player_game_logs", db.bind)
    df["date"] = pd.to_datetime(df["date"])
    numeric = [c for c in df.columns if c not in ("team_id", "season", "date", "athlete_id")]
    # A player who did not play has no line: all of her numbers are 0.
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df["impact"] = game_impact(df)
    return df


def quality_weights(minutes: pd.DataFrame, impact: pd.DataFrame) -> pd.DataFrame:
    """Dates x players: her impact per minute before each date, shrunk toward the team's,
    relative to the team's. 1.0 is an average player for this team; 1.0 too when there is
    nothing to go on."""
    prior_minutes, prior_impact = minutes.shift(1).cumsum(), impact.shift(1).cumsum()
    team_rate = prior_impact.sum(axis=1) / prior_minutes.sum(axis=1).replace(0, np.nan)
    shrink = pd.DataFrame(np.outer(team_rate.fillna(0.0), np.full(minutes.shape[1], QUALITY_SHRINK_MINUTES)),
                          index=minutes.index, columns=minutes.columns)
    rate = (prior_impact.fillna(0.0) + shrink) / (prior_minutes.fillna(0.0) + QUALITY_SHRINK_MINUTES)
    return rate.div(team_rate.replace(0, np.nan), axis=0).clip(lower=0.0, upper=QUALITY_WEIGHT_CAP).fillna(1.0)


def compute_quality_availability(
    player_logs: pd.DataFrame, window: int = AVAILABILITY_WINDOW
) -> pd.DataFrame:
    """compute_availability with each missing player's share weighted by quality_weights.
    One row per (team_id, date) with `out_quality`. Only earlier games are used."""
    required = {"team_id", "season", "date", "athlete_id", "minutes", "impact"}
    missing_cols = required - set(player_logs.columns)
    if missing_cols:
        raise ValueError(f"compute_quality_availability: player logs are missing {sorted(missing_cols)}")
    if player_logs.empty:
        return pd.DataFrame(columns=["team_id", "date", "out_quality"])

    last_team = _last_teams(player_logs)
    records = []
    for (team_id, season), group in player_logs.groupby(["team_id", "season"], sort=False):
        panel = (group.pivot_table(index="date", columns="athlete_id", values="minutes", aggfunc="sum")
                      .sort_index().fillna(0.0))
        if panel.empty:
            continue
        impact = (group.pivot_table(index="date", columns="athlete_id", values="impact", aggfunc="sum")
                       .reindex(index=panel.index, columns=panel.columns).fillna(0.0))
        share = panel.div(panel.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        expected = share.shift(1).rolling(window, min_periods=1).mean()
        missing = (panel <= 0) & expected.notna() & ~_moved(last_team, season, team_id, panel)
        weighted = expected * quality_weights(panel, impact)
        records.append(pd.DataFrame({"team_id": team_id, "date": panel.index,
                                     "out_quality": weighted.where(missing, 0.0).sum(axis=1).to_numpy()}))
    return pd.concat(records, ignore_index=True)


def add_quality_features(games: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    """Attach home/away quality-weighted missing share, 0 when unknown, as for out_share."""
    df = games.copy()
    for side in ("home", "away"):
        df = df.merge(quality.rename(columns={"team_id": f"{side}_team_id", "out_quality": f"{side}_out_quality"}),
                      on=[f"{side}_team_id", "date"], how="left")
        df[f"{side}_out_quality"] = df[f"{side}_out_quality"].astype(float).fillna(0.0)
    return df


def add_availability_features(
    games: pd.DataFrame, availability: pd.DataFrame
) -> pd.DataFrame:
    """Attach home/away missing-minutes share, defaulting to 0 when unknown."""
    df = games.copy()
    if availability is None or availability.empty:
        df["home_out_share"] = 0.0
        df["away_out_share"] = 0.0
        return df

    for side in ("home", "away"):
        df = df.merge(
            availability.rename(columns={"team_id": f"{side}_team_id",
                                         "out_share": f"{side}_out_share"}),
            on=[f"{side}_team_id", "date"], how="left")
        df[f"{side}_out_share"] = df[f"{side}_out_share"].fillna(0.0)
    return df


# --------------------------------------------------------------------------
# assembling the model matrix  (improvement #3: differences)
# --------------------------------------------------------------------------
DIFF_METRICS = [
    ("off_rtg", "d_off_rtg"),
    ("def_rtg", "d_def_rtg"),
    ("net_rtg_short", "d_net_rtg_short"),
    ("efg", "d_efg"),
    ("opp_efg", "d_opp_efg"),
    ("tov_pct", "d_tov_pct"),
    ("opp_tov_pct", "d_opp_tov_pct"),
    ("orb_pct", "d_orb_pct"),
    ("drb_pct", "d_drb_pct"),
    ("ft_rate", "d_ft_rate"),
    ("opp_ft_rate", "d_opp_ft_rate"),
]

FEATURE_SETS: Dict[str, List[str]] = {
    # Cheapest baseline: rating gap plus home court.
    "elo_only": ["d_elo", "home_court"],
    # Elo plus schedule situation.
    "elo_rest": ["d_elo", "home_court", "d_rest_days", "d_is_b2b", "d_games_last_7"],
    # Efficiency without Elo.
    "ratings": ["d_off_rtg", "d_def_rtg", "d_net_rtg_short", "home_court",
                "d_rest_days", "d_is_b2b", "d_games_last_7"],
    # Four factors without Elo.
    "four_factors": ["d_efg", "d_opp_efg", "d_tov_pct", "d_opp_tov_pct",
                     "d_orb_pct", "d_drb_pct", "d_ft_rate", "d_opp_ft_rate",
                     "home_court", "d_rest_days", "d_is_b2b", "d_games_last_7"],
    # Elo + pace-adjusted efficiency + home court. Ablation on 2022-2026 showed
    # the four factors and the rest/schedule group are net noise on top of
    # these, so the smaller model both scores better and generalises better.
    "lean": ["d_elo", "d_off_rtg", "d_def_rtg", "d_net_rtg_short", "home_court"],
    # Lean plus the reconstructed availability signal.
    "lean_avail": ["d_elo", "d_off_rtg", "d_def_rtg", "d_net_rtg_short",
                   "home_court", "d_out_share"],
    # Lean with each missing player's share weighted by her quality (B8).
    "lean_avail_q": ["d_elo", "d_off_rtg", "d_def_rtg", "d_net_rtg_short",
                     "home_court", "d_out_quality"],
    # Everything.
    "full": ["d_elo", "d_off_rtg", "d_def_rtg", "d_net_rtg_short",
             "d_efg", "d_opp_efg", "d_tov_pct", "d_opp_tov_pct",
             "d_orb_pct", "d_drb_pct", "d_ft_rate", "d_opp_ft_rate",
             "home_court", "d_rest_days", "d_is_b2b", "d_games_last_7"],
}
# Availability difference (share of normal minutes missing, home minus away).
INJURY_FEATURE = "d_out_share"
# The same, weighted by each missing player's quality.
QUALITY_FEATURE = "d_out_quality"


def add_difference_features(games: pd.DataFrame) -> pd.DataFrame:
    """Home minus away for every paired feature, plus the home-court flag."""
    df = games.copy()

    for metric, name in DIFF_METRICS:
        df[name] = df[f"home_r_{metric}"] - df[f"away_r_{metric}"]

    df["d_rest_days"] = df["home_rest_days"] - df["away_rest_days"]
    df["d_is_b2b"] = df["home_is_b2b"] - df["away_is_b2b"]
    df["d_games_last_7"] = df["home_games_last_7"] - df["away_games_last_7"]
    df["d_elo"] = df["home_elo_pre"] - df["away_elo_pre"]

    if "home_out_share" in df.columns:
        df[INJURY_FEATURE] = df["home_out_share"] - df["away_out_share"]
    if "home_out_quality" in df.columns:
        df[QUALITY_FEATURE] = df["home_out_quality"] - df["away_out_quality"]

    # No home court in a neutral-site season.
    df["home_court"] = (~df["season"].isin(NEUTRAL_SEASONS)).astype(float)
    df["target"] = df["home_won"].astype(int)
    return df


def build_dataset(
    db: Session,
    feature_set: str = "full",
    include_injuries: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """End-to-end: database -> model-ready game table.

    Returns the full frame (features plus context columns) and the list of
    feature column names to train on.
    """
    logs = load_game_logs(db)
    if logs.empty:
        raise SystemExit("game_logs is empty -- run: python -m wnba.scraping.basketball_reference")

    logs = add_efficiency_metrics(logs)
    logs = add_rolling_features(logs)
    logs = add_rest_features(logs)

    games = build_game_table(logs)

    ratings = elo.compute_elo(games[[
        "game_key", "date", "season", "home_team_id", "away_team_id",
        "home_pts", "away_pts", "home_won"]], returning=returning_shares(load_player_logs(db)))
    games = games.merge(ratings, on="game_key", how="left")

    if include_injuries:
        # Training uses availability reconstructed from box scores: it is the
        # only source with history (all nine seasons). Injury reports carry
        # current status only, so they feed live predictions
        # (predict.missing_share), never training.
        games = add_availability_features(
            games, compute_availability(load_player_logs(db)))
        games = add_quality_features(games, compute_quality_availability(load_player_impact(db)))
    games = add_difference_features(games)

    # Feature-set membership is explicit. Auto-appending the availability
    # column to every set made "lean" and "lean_avail" the same model, which
    # silently destroyed the comparison between them.
    feature_cols = list(FEATURE_SETS[feature_set])
    if INJURY_FEATURE in feature_cols and INJURY_FEATURE not in games.columns:
        raise SystemExit(
            f"feature set {feature_set!r} needs {INJURY_FEATURE}, but no "
            "availability or injury data is loaded -- run: "
            "python -m wnba.scraping.player_logs")

    # A game is usable once both teams have enough history for the windows.
    games = games.dropna(subset=feature_cols).reset_index(drop=True)
    return games, feature_cols


def team_form_snapshot(db: Session, game_date: Optional[date] = None) -> Tuple[pd.DataFrame, Dict[int, float]]:
    """Each team's latest rolling form and Elo, for predicting upcoming games.

    `game_date` (default today) decides the season: on a later season's date the
    ratings get the new-season pull, as they do in training."""
    logs = load_game_logs(db)
    logs = add_efficiency_metrics(logs)
    logs = add_rolling_features(logs)
    logs = add_rest_features(logs)
    games = build_game_table(logs)

    ratings = elo.final_ratings(games[[
        "game_key", "date", "season", "home_team_id", "away_team_id",
        "home_pts", "away_pts", "home_won"]],
        for_season=current_season(game_date or us_today()),
        returning=returning_shares(load_player_logs(db)))

    # The rolling columns on a team's most recent row exclude that game, so
    # recompute them over the last games including it.
    latest = []
    for team_id, group in logs.groupby("team_id"):
        group = group.sort_values("date")
        row = {"team_id": team_id, "last_game": group["date"].iloc[-1]}
        for metric in ROLL_METRICS:
            row[f"r_{metric}"] = group[metric].tail(LONG_WINDOW).mean()
        row["r_net_rtg_short"] = group["net_rtg"].tail(SHORT_WINDOW).mean()
        latest.append(row)

    return pd.DataFrame(latest), ratings
