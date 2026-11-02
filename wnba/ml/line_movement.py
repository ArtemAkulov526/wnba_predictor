"""How game lines moved from open to close, and whether that says when to bet.

The close already includes every move, so movement cannot beat it. Its one practical use is
timing. For the model's side at the OPENING price (out-of-sample predictions, as in
market.load_predictions), this measures the average closing line value, open to close:

    positive, 95% interval excluding 0, positive in both halves of the season -> bet early
    negative under the same conditions                                        -> wait for the close
    anything else                                                             -> no rule

Those conditions were fixed in the plan before the study was run.

Usage:
    python -m wnba.ml.line_movement --season 2026
    python -m wnba.ml.line_movement --season 2026 --from 2026-10-01 --to 2026-10-31 --games
"""
from __future__ import annotations

import argparse
from typing import Optional

import numpy as np
import pandas as pd

from wnba.dates import current_season
from wnba.ml import tracking
from wnba.paths import DATA_DIR

BOOTSTRAPS = 5000


def _no_vig(home: pd.Series, away: pd.Series) -> pd.Series:
    return (1 / home) / (1 / home + 1 / away)


def add_movement(df: pd.DataFrame) -> pd.DataFrame:
    """Keeps games with both prices. clv is the close's no-vig % minus the open's, for the model's side."""
    d = df.dropna(subset=["home_ml_open", "away_ml_open", "home_ml", "away_ml"]).copy()
    d["open_prob"] = _no_vig(d["home_ml_open"], d["away_ml_open"])
    d["close_prob"] = _no_vig(d["home_ml"], d["away_ml"])
    d["model_side"] = np.where(d["prob"] >= 0.5, "home", "away")
    move = d["close_prob"] - d["open_prob"]
    d["clv"] = np.where(d["model_side"] == "home", move, -move)
    return d


def unmoved(d: pd.DataFrame) -> int:
    """Games whose price did not move from open to close."""
    return int(((d["home_ml"] == d["home_ml_open"]) & (d["away_ml"] == d["away_ml_open"])).sum())


def _interval(values: np.ndarray, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (BOOTSTRAPS, len(values))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def timing_rule(d: pd.DataFrame) -> dict:
    """The plan's three outcomes, with n, mean and interval overall and for each half of the season."""
    d = d.sort_values("game_date", kind="stable")
    values = d["clv"].to_numpy(dtype=float)
    half = len(values) // 2
    parts = {"first_half": values[:half], "second_half": values[half:]}
    low, high = _interval(values)
    out = {"n": len(values), "mean": float(values.mean()), "low": low, "high": high}
    for name, part in parts.items():
        lo, hi = _interval(part)
        out[name] = {"n": len(part), "mean": float(part.mean()), "low": lo, "high": hi}
    if low > 0 and all(p.mean() > 0 for p in parts.values()):
        out["rule"] = "bet early (at the open)"
    elif high < 0 and all(p.mean() < 0 for p in parts.values()):
        out["rule"] = "wait for the close"
    else:
        out["rule"] = "no rule"
    return out


def load_season(season: int, start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    from wnba.ml.market import load_predictions
    preds = load_predictions(season)
    odds = pd.read_csv(DATA_DIR / "espn_odds.csv", dtype={"game_date": str})
    odds = odds[odds["status"] == "close"]
    d = preds.merge(odds[["game_date", "home", "away", "home_ml_open", "away_ml_open", "home_ml", "away_ml",
                          "home_spread_open", "home_spread"]], on=["game_date", "home", "away"])
    if start:
        d = d[d["game_date"] >= start]
    if end:
        d = d[d["game_date"] <= end]
    return d


def print_games(d: pd.DataFrame) -> None:
    """Per game: open to close, which way it moved, and where the model and the owner sat."""
    picks = tracking.read_log()
    owner = {(r.game_date, r.home, r.away): r.user_pick for r in picks.itertuples()}
    print(f"{'date':10} {'game':9} {'home % open':>11} {'close':>7} {'spread':>13} {'model':>6} {'you':>5}  CLV for the model")
    for r in d.sort_values("game_date").itertuples():
        spread = f"{r.home_spread_open:+.1f}>{r.home_spread:+.1f}" if pd.notna(r.home_spread_open) else "-"
        side = r.home if r.model_side == "home" else r.away
        print(f"{r.game_date} {r.away}@{r.home:4} {r.open_prob:11.1%} {r.close_prob:7.1%} {spread:>13} {side:>6} "
              f"{str(owner.get((r.game_date, r.home, r.away)) or '-'):>5}  {r.clv:+.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Line movement and the when-to-bet study.")
    ap.add_argument("--season", type=int, default=current_season())
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--games", action="store_true", help="list every game")
    args = ap.parse_args()
    raw = load_season(args.season, args.start, args.end)
    d = add_movement(raw)
    if args.games:
        print_games(d)
    r = timing_rule(d)
    print(f"\n{args.season}: {r['n']} games with an opening and a closing price ({len(raw) - len(d)} without); "
          f"{unmoved(d)} did not move")
    print(f"closing line value of the model's side, from the open: mean {r['mean']:+.2%}, "
          f"95% interval [{r['low']:+.2%}, {r['high']:+.2%}]")
    for name in ("first_half", "second_half"):
        p = r[name]
        print(f"  {name.replace('_', ' '):12} n={p['n']:3d}  mean {p['mean']:+.2%}  [{p['low']:+.2%}, {p['high']:+.2%}]")
    print(f"RESULT: {r['rule']}")


if __name__ == "__main__":
    main()
