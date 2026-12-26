"""Series and title picks: the owner's call, the model's at the time, the price, the result.

Kept apart from `tracking report` and never added to its totals, because a series bet overlaps
the game bets on the same team. No prediction changes. 2026 cannot be backfilled: no picks or
series odds were recorded then.

One row per pick in data/series_log.csv. The model's probability is stored when the pick is
logged and never recomputed. A pick made after the series started is marked mid_series and
reported apart. Odds are optional and typed in by hand: --odds is the price of your pick, or of
--high when you make none, and --other-odds is the other side's.

Usage:
    python -m wnba.ml.series_log add --season 2027 --market semifinals --high GSV --low LVA \\
        --pick GSV --confidence 0.6 --odds 1.5 --other-odds 2.6 --bookmaker beton --auto-injuries
    python -m wnba.ml.series_log add --season 2027 --market champion --high GSV --pick GSV \\
        --confidence 0.3 --odds 3.5 --seeds MIN,GSV,LVA,ATL,WAS,IND,DAL,NYL
    python -m wnba.ml.series_log closing --season 2027 --market semifinals --high GSV --low LVA --odds 1.4 --other-odds 2.9
    python -m wnba.ml.series_log grade
    python -m wnba.ml.series_log result --season 2027 --market semifinals --high GSV --low LVA --high-wins 3 --low-wins 1
    python -m wnba.ml.series_log report
"""
from __future__ import annotations

import argparse
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import pandas as pd

from wnba.csvio import write_csv
from wnba.ml import series
from wnba.ml.tracking import expected_value, market_probability
from wnba.paths import DATA_DIR

LOG_PATH = DATA_DIR / "series_log.csv"
MARKETS = ("first_round", "semifinals", "finals", "champion")
WINS_NEEDED = {"first_round": 2, "semifinals": 3, "finals": 4}
COLUMNS = ["season", "market", "high", "low", "state", "mid_series", "user_pick", "user_prob", "tags", "note", "model_prob",
           "pick_odds", "other_odds", "bookmaker", "odds_at", "closing_pick_odds", "closing_other_odds",
           "winner", "high_wins", "low_wins", "result_source", "created_at", "graded_at"]
NUMERIC = ["season", "user_prob", "model_prob", "pick_odds", "other_odds", "closing_pick_odds", "closing_other_odds",
           "high_wins", "low_wins"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_log(path: Path = LOG_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["mid_series"] = df["mid_series"].map(lambda v: str(v).lower() == "true").astype(object)
    for c in set(COLUMNS) - set(NUMERIC) - {"mid_series"}:
        df[c] = pd.Series([None if (isinstance(v, float) and math.isnan(v)) else v for v in df[c]], index=df.index, dtype="object")
    return df[COLUMNS]


def _parse_state(state: str) -> Tuple[int, int]:
    m = re.fullmatch(r"(\d)-(\d)", state)
    if not m:
        raise ValueError(f"state must look like 1-0 (higher seed's wins first), got {state!r}")
    return int(m[1]), int(m[2])


def add_pick(path: Path, season: int, market: str, high: str, low: Optional[str], state: str = "0-0",
             pick: Optional[str] = None, user_prob: Optional[float] = None, pick_odds: Optional[float] = None,
             other_odds: Optional[float] = None, bookmaker: Optional[str] = None, tags: Optional[str] = None,
             note: Optional[str] = None, game_prob: Optional[Callable] = None,
             model_prob: Optional[float] = None) -> dict:
    """Log a pick. For a series the model's chance of the higher seed comes from series_win, from
    `game_prob(high, low)` -> (P(high wins at home), P(high wins away)). For `champion`, pass it as
    `model_prob` (from series.bracket_odds); `high` is the team picked."""
    if market not in MARKETS:
        raise ValueError(f"market must be one of {MARKETS}, got {market!r}")
    wins = _parse_state(state)
    if pick is not None and pick not in (high, low):
        raise ValueError(f"pick {pick!r} must be {high} or {low}")
    if market != "champion" and low is None:
        raise ValueError("a series needs both teams")
    if model_prob is None:
        if game_prob is None:
            raise ValueError("needs game_prob, or model_prob for a champion row")
        p_home, p_away = game_prob(high, low)
        model_prob = series.series_win(p_home, p_away, series.FORMATS[market], wins)
    row = {"season": season, "market": market, "high": high, "low": low, "state": state, "mid_series": wins != (0, 0),
           "user_pick": pick, "user_prob": user_prob, "tags": tags, "note": note, "model_prob": round(float(model_prob), 4),
           "pick_odds": pick_odds, "other_odds": other_odds, "bookmaker": bookmaker,
           "odds_at": _now() if pick_odds else None, "created_at": _now()}
    df = read_log(path)
    new = pd.DataFrame([{c: row.get(c) for c in COLUMNS}])
    write_csv(new if df.empty else pd.concat([df, new], ignore_index=True), path)
    return row


def champion_prob(seeds: List[str], game_prob: Callable, team: str) -> float:
    """The model's chance of `team` winning the title, for a champion row."""
    return series.bracket_odds(seeds, game_prob)[team]["title"]


def _find(df: pd.DataFrame, season: int, market: str, high: str, low: Optional[str]) -> pd.Series:
    rows = (df["season"] == season) & (df["market"] == market) & (df["high"] == high)
    if low is not None:
        rows &= df["low"] == low
    if not rows.any():
        raise ValueError(f"no such row: {season} {market} {high} {low}")
    return rows


def record_closing(path: Path, season: int, market: str, high: str, low: Optional[str], pick_odds: float,
                   other_odds: Optional[float] = None) -> None:
    df = read_log(path)
    rows = _find(df, season, market, high, low)
    df.loc[rows, "closing_pick_odds"], df.loc[rows, "closing_other_odds"] = pick_odds, other_odds
    write_csv(df, path)


def record_result(path: Path, season: int, market: str, high: str, low: Optional[str], high_wins: int, low_wins: int,
                  winner: Optional[str] = None) -> None:
    """Enter a result by hand, for when box scores lag."""
    df = read_log(path)
    rows = _find(df, season, market, high, low)
    df.loc[rows, ["high_wins", "low_wins"]] = high_wins, low_wins
    df.loc[rows, "winner"] = winner or (high if high_wins > low_wins else low)
    df.loc[rows, "result_source"], df.loc[rows, "graded_at"] = "manual", _now()
    write_csv(df, path)


def _wins(games: pd.DataFrame, season: int, a: str, b: str) -> Tuple[int, int]:
    rows = games[games["season"] == season]
    return (int(((rows["winner"] == a) & (rows["loser"] == b)).sum()),
            int(((rows["winner"] == b) & (rows["loser"] == a)).sum()))


def _champion(games: pd.DataFrame, season: int) -> Optional[str]:
    """The team with four wins over one opponent: only the Finals go that far."""
    rows = games[games["season"] == season]
    counts = rows.groupby(["winner", "loser"]).size()
    finals = counts[counts >= WINS_NEEDED["finals"]]
    return finals.index[0][0] if len(finals) else None


def grade(path: Path, games: pd.DataFrame) -> int:
    """Settle finished series from playoff games (date, winner, loser, season). Graded rows and
    series still running are left alone. Returns rows graded."""
    df = read_log(path)
    done = 0
    for i in df.index[df["winner"].isna()]:
        season, market = int(df.at[i, "season"]), df.at[i, "market"]
        if market == "champion":
            winner = _champion(games, season)
            if winner is None:
                continue
        else:
            high, low = df.at[i, "high"], df.at[i, "low"]
            high_wins, low_wins = _wins(games, season, high, low)
            if max(high_wins, low_wins) < WINS_NEEDED[market]:
                continue
            winner = high if high_wins > low_wins else low
            df.at[i, "high_wins"], df.at[i, "low_wins"] = high_wins, low_wins
        df.at[i, "winner"] = winner
        df.at[i, "result_source"], df.at[i, "graded_at"] = "game_logs", _now()
        done += 1
    if done:
        write_csv(df, path)
    return done


def _playoff_games(db) -> pd.DataFrame:
    return pd.read_sql("""SELECT to_char(g.date,'YYYY-MM-DD') date, w.abbreviation winner, l.abbreviation loser, g.season
                          FROM game_logs g JOIN teams w ON w.id = g.team_id JOIN teams l ON l.id = g.opponent_id
                          WHERE g.is_playoff AND g.won""", db.bind)


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _log_loss(probs: List[float], hits: List[bool]) -> Optional[float]:
    if not probs:
        return None
    return sum(-math.log(max(p if h else 1 - p, 1e-6)) for p, h in zip(probs, hits)) / len(probs)


def _block(rows: pd.DataFrame) -> dict:
    """Model vs owner on graded rows. Rows without odds count in accuracy but not in units.
    `pick_odds` is the price of the owner's pick, or of `high` when there is none. The model's
    units need a price on the side it takes, so each has its own count."""
    user_p, user_h, model_p, model_h, clv = [], [], [], [], []
    user_correct = model_correct = units_n = model_units_n = no_odds = 0
    user_units = model_units = 0.0
    for r in rows.itertuples():
        # Below 50% the model backs "not `high`": the other team, or on a champion row, which
        # has no `low`, the rest of the field. So it's judged on `high`, not on a named side.
        model_back_high = r.model_prob >= 0.5
        model_side = r.high if model_back_high else r.low
        model_hit = model_back_high == (r.high == r.winner)
        model_p.append(max(r.model_prob, 1 - r.model_prob))
        model_h.append(model_hit)
        model_correct += model_hit
        if r.user_pick is not None:
            hit = r.user_pick == r.winner
            user_correct += hit
            if pd.notna(r.user_prob):
                user_p.append(r.user_prob)
                user_h.append(hit)
        if pd.isna(r.pick_odds):
            no_odds += 1
            continue
        priced_side = r.high if r.user_pick is None else r.user_pick
        model_odds = r.pick_odds if model_side == priced_side else r.other_odds
        if pd.notna(model_odds):
            model_units_n += 1
            model_units += (model_odds - 1) if model_hit else -1.0
        if r.user_pick is not None:
            units_n += 1
            user_units += (r.pick_odds - 1) if r.user_pick == r.winner else -1.0
            if pd.notna(r.closing_pick_odds) and pd.notna(r.other_odds) and pd.notna(r.closing_other_odds):
                clv.append(market_probability(r.closing_pick_odds, r.closing_other_odds)
                           - market_probability(r.pick_odds, r.other_odds))
    briers = lambda p, h: sum((x - float(y)) ** 2 for x, y in zip(p, h)) / len(p) if p else None
    return {"n": len(rows), "user_correct": user_correct, "model_correct": model_correct,
            "user_log_loss": _log_loss(user_p, user_h), "model_log_loss": _log_loss(model_p, model_h),
            "user_brier": briers(user_p, user_h), "model_brier": briers(model_p, model_h),
            "units_n": units_n, "model_units_n": model_units_n, "no_odds": no_odds, "user_units": user_units, "model_units": model_units,
            "clv": sum(clv) / len(clv) if clv else None, "clv_n": len(clv)}


def summary(df: pd.DataFrame) -> dict:
    done = df[df["winner"].notna()]
    out = {}
    for label, rows in (("pre-series", done[~done["mid_series"].astype(bool)]), ("mid-series", done[done["mid_series"].astype(bool)])):
        out[label] = {m: _block(g) for m, g in rows.groupby("market")}
    return out


def report(path: Path = LOG_PATH) -> None:
    df = read_log(path)
    if df.empty:
        print(f"series log is empty ({path})")
        return
    fmt = lambda v: "-" if v is None else f"{v:.4f}"
    print(f"logged {len(df)}   graded {int(df['winner'].notna().sum())}")
    for label, block in summary(df).items():
        print(f"\n{label}")
        for market, s in block.items():
            print(f"  {market:12} n={s['n']:3d}  you {s['user_correct']}, model {s['model_correct']} right   "
                  f"log loss you {fmt(s['user_log_loss'])}, model {fmt(s['model_log_loss'])}   "
                  f"Brier you {fmt(s['user_brier'])}, model {fmt(s['model_brier'])}")
            clv = "" if s["clv"] is None else f"   closing line value {s['clv']:+.1%} on {s['clv_n']}"
            print(f"  {'':12} 1 unit each: you {s['user_units']:+.2f} on {s['units_n']}, "
                  f"model {s['model_units']:+.2f} on {s['model_units_n']}; {s['no_odds']} without odds{clv}")
    print("\nnote: about 7 series a season is a small sample, and these are not added to the team or props totals.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Series and title picks.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    for flag in ("--market", "--high"):
        a.add_argument(flag, required=True)
    a.add_argument("--season", type=int, required=True)
    a.add_argument("--low")
    a.add_argument("--state", default="0-0", help="wins so far, higher seed first")
    a.add_argument("--pick")
    a.add_argument("--confidence", type=float)
    a.add_argument("--odds", type=float, help="price of your pick, or of --high when you make none")
    a.add_argument("--other-odds", type=float, help="price of the other side")
    a.add_argument("--bookmaker")
    a.add_argument("--tags")
    a.add_argument("--note")
    a.add_argument("--seeds", help="for champion: the bracket, 1 to 8, comma-separated")
    a.add_argument("--auto-injuries", action="store_true")
    c = sub.add_parser("closing")
    r = sub.add_parser("result")
    for p in (c, r):
        p.add_argument("--season", type=int, required=True)
        p.add_argument("--market", required=True)
        p.add_argument("--high", required=True)
        p.add_argument("--low")
    c.add_argument("--odds", type=float, required=True)
    c.add_argument("--other-odds", type=float)
    r.add_argument("--high-wins", type=int, required=True)
    r.add_argument("--low-wins", type=int, required=True)
    r.add_argument("--winner", help="for a champion row")
    sub.add_parser("grade")
    sub.add_parser("report")
    args = ap.parse_args()

    if args.cmd == "add":
        prob = series.model_game_prob(args.auto_injuries)
        try:
            model_prob = None
            if args.market == "champion":
                if not args.seeds:
                    ap.error("--seeds is needed for a champion pick")
                model_prob = champion_prob(args.seeds.upper().split(","), prob, args.high.upper())
            row = add_pick(LOG_PATH, args.season, args.market, args.high.upper(), args.low.upper() if args.low else None,
                           args.state, args.pick.upper() if args.pick else None, args.confidence, args.odds, args.other_odds,
                           args.bookmaker, args.tags, args.note, game_prob=prob, model_prob=model_prob)
        finally:
            prob.close()
        print(f"logged; model gives {row['high']} {row['model_prob']:.1%}")
        if args.odds and args.confidence:
            print(f"your EV {expected_value(args.confidence, args.odds):+.1%}")
    elif args.cmd == "closing":
        record_closing(LOG_PATH, args.season, args.market, args.high.upper(), args.low.upper() if args.low else None,
                       args.odds, args.other_odds)
    elif args.cmd == "result":
        record_result(LOG_PATH, args.season, args.market, args.high.upper(), args.low.upper() if args.low else None,
                      args.high_wins, args.low_wins, args.winner.upper() if args.winner else None)
    elif args.cmd == "grade":
        from wnba.db import SessionLocal
        db = SessionLocal()
        try:
            print("graded", grade(LOG_PATH, _playoff_games(db)))
        finally:
            db.close()
    else:
        report()


if __name__ == "__main__":
    main()
