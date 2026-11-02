"""Where the winner model loses: walk-forward predictions broken down by bucket.

The feature set and C come from models/metadata.json, as in wnba.ml.market, and
each season is predicted only from earlier seasons (train.walk_forward). Prints
log loss, Brier, accuracy and n by Elo gap, game number in season, month, and
regular season vs playoffs. Every table covers all the games, so merged buckets
give the numbers `train` reports.

A game's number is the LOWER of the two teams' numbers: a game counts as early
if it is early for either team. Numbers restart each season and playoff games
count. Games too early to have features (an expansion team's first) are not
predicted, so they are not in any bucket.

    python scripts/diagnose.py
    python scripts/diagnose.py --seasons 2025 2026
"""
from __future__ import annotations

import argparse
import calendar
import json
import sys
from pathlib import Path
from typing import Dict, List

# Allow both `python scripts/<name>.py` and `python -m scripts.<name>`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from wnba.dates import current_season
from wnba.db import SessionLocal
from wnba.ml import features, train
from wnba.paths import MODELS_DIR

REQUIRED = ["game_key", "date", "target", "prob", "d_elo", "game_number", "is_playoff"]
GAME_BINS, GAME_LABELS = [0, 1, 3, 6, 10, 20, np.inf], ["1", "2-3", "4-6", "7-10", "11-20", "21+"]
EARLY_BINS, EARLY_LABELS = [0, 5, 20, np.inf], ["1-5", "6-20", "21+"]
ELO_BINS, ELO_LABELS = [0, 40, 80, 120, 160, np.inf], ["0-40", "40-80", "80-120", "120-160", "160+"]
TITLES = {"elo_gap": "BY ELO GAP (absolute, before home court)",
          "game_of_season": "BY GAME NUMBER IN SEASON",
          "early_season": "EARLY SEASON VS LATER",
          "month": "BY MONTH", "stage": "REGULAR SEASON VS PLAYOFFS"}


# --------------------------------------------------------------------------
# buckets
# --------------------------------------------------------------------------
def team_game_numbers(team_games: pd.DataFrame) -> pd.DataFrame:
    """Each team-game's number within its team and season. (features' games_played
    runs across seasons.)"""
    out = team_games[["team_id", "season", "date"]].sort_values(["team_id", "date"]).copy()
    out["game_number"] = out.groupby(["team_id", "season"]).cumcount() + 1
    return out


def add_game_number(preds: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    numbers = team_game_numbers(team_games)[["team_id", "date", "game_number"]]
    out = preds.copy()
    for side in ("home", "away"):
        out = out.merge(numbers.rename(columns={"team_id": f"{side}_team_id", "game_number": f"{side}_n"}),
                        on=[f"{side}_team_id", "date"], how="left", validate="many_to_one")
    if out[["home_n", "away_n"]].isna().any(axis=None):
        raise ValueError("no game number for some predictions: their team-games are not in game_logs")
    out["game_number"] = out[["home_n", "away_n"]].min(axis=1).astype(int)
    return out.drop(columns=["home_n", "away_n"])


def game_bucket(numbers: pd.Series) -> pd.Series:
    return pd.cut(numbers, GAME_BINS, labels=GAME_LABELS)


def early_bucket(numbers: pd.Series) -> pd.Series:
    return pd.cut(numbers, EARLY_BINS, labels=EARLY_LABELS)


def elo_bucket(d_elo: pd.Series) -> pd.Series:
    return pd.cut(d_elo.abs(), ELO_BINS, labels=ELO_LABELS, right=False)


def month_bucket(dates: pd.Series) -> pd.Series:
    names = list(calendar.month_abbr)[1:]
    return pd.Series(pd.Categorical(dates.dt.month.map(lambda m: names[m - 1]), categories=names),
                     index=dates.index)


def stage_bucket(is_playoff: pd.Series) -> pd.Series:
    return pd.Series(pd.Categorical(np.where(is_playoff.astype(bool), "playoffs", "regular season"),
                                    categories=["regular season", "playoffs"]), index=is_playoff.index)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def breakdown(df: pd.DataFrame, key: pd.Series) -> pd.DataFrame:
    """n, log loss, Brier and accuracy per bucket, clipped as in train.score."""
    rows = []
    for bucket, part in df.groupby(key, observed=True, sort=True):
        y = part["target"].to_numpy(dtype=float)
        p = np.clip(part["prob"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
        rows.append({"bucket": str(bucket), "n": len(part),
                     "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                     "brier": float(np.mean((p - y) ** 2)),
                     "accuracy": float(np.mean((p >= 0.5) == y))})
    return pd.DataFrame(rows, columns=["bucket", "n", "log_loss", "brier", "accuracy"])


def all_breakdowns(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"predictions are missing columns: {missing}")
    empty = [c for c in REQUIRED if df[c].isna().any()]
    if empty:
        raise ValueError(f"predictions have empty values in: {empty}")
    if df["game_key"].duplicated().any():
        raise ValueError("predictions have duplicate games")
    return {"elo_gap": breakdown(df, elo_bucket(df["d_elo"])),
            "game_of_season": breakdown(df, game_bucket(df["game_number"])),
            "early_season": breakdown(df, early_bucket(df["game_number"])),
            "month": breakdown(df, month_bucket(df["date"])),
            "stage": breakdown(df, stage_bucket(df["is_playoff"]))}


# --------------------------------------------------------------------------
# the walk-forward predictions with what the buckets need
# --------------------------------------------------------------------------
def predictions(db, feature_set: str, c: float, seasons: List[int]) -> pd.DataFrame:
    games, cols = features.build_dataset(db, feature_set)
    preds = train.walk_forward(games, cols, seasons, c)
    context = games[["game_key", "date", "home_team_id", "away_team_id", "d_elo"]]
    out = preds.merge(context, on="game_key", validate="one_to_one")

    team_games = pd.read_sql("SELECT team_id, season, date, is_playoff FROM game_logs", db.bind)
    team_games["date"] = pd.to_datetime(team_games["date"])
    out = add_game_number(out, team_games)
    flags = team_games[["team_id", "date", "is_playoff"]].rename(columns={"team_id": "home_team_id"})
    return out.merge(flags, on=["home_team_id", "date"], how="left", validate="one_to_one")


def main() -> None:
    now = current_season()
    parser = argparse.ArgumentParser(description="Error breakdowns of the winner model.")
    parser.add_argument("--seasons", type=int, nargs="+", default=list(range(now - 4, now + 1)))
    args = parser.parse_args()

    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    db = SessionLocal()
    try:
        preds = predictions(db, meta["feature_set"], meta["C"], args.seasons)
    finally:
        db.close()

    overall = train.score(preds["target"].to_numpy(), preds["prob"].to_numpy())
    print(f"walk-forward {args.seasons}, feature set {meta['feature_set']}, C={meta['C']}")
    print(f"ALL  {overall}")
    for name, table in all_breakdowns(preds).items():
        print(f"\n{TITLES[name]}")
        print(f"  {'bucket':16} {'n':>5} {'log loss':>9} {'Brier':>7} {'accuracy':>9}")
        for r in table.itertuples():
            print(f"  {r.bucket:16} {r.n:5d} {r.log_loss:9.4f} {r.brier:7.4f} {r.accuracy:9.1%}")


if __name__ == "__main__":
    main()
