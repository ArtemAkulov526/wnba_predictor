"""Props replay: recompute the props model on every logged prop, as of its date.

The logged model_mean / model_p_over are what the code said at pick time. To
judge a change to the props model, the same real lines are projected again with
the current code, using only what was known then: box scores strictly before
the game's date (props.project_game's `as_of`), and the injury report as it was
before the prop's odds_at (official_injuries.archived_report).

One projection per game, so the report is the one older than ALL of that game's
props, i.e. before the earliest odds_at. Writes its own CSV; never touches the log.

--report chooses the injury input:
    archive  the archived report for every prop: how changes are evaluated
    none     no report, full strength
    logged   none before 2026-10-07, archive after: how the logged numbers were
             made, to check that the replay reproduces them

Elo is not on this path: totals and props do not use it.

Usage:
    python -m wnba.ml.props_replay --out data/replay_frozen.csv
    python -m wnba.ml.props_replay --out data/replay_repro.csv --report logged
    python -m wnba.ml.props_replay --out data/replay_x.csv --from 2026-10-17 --to 2026-10-31
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
import pandas as pd

from wnba.csvio import write_csv
from wnba.db import SessionLocal
from wnba.ml import props, props_log
from wnba.ml.props_log import _ev, _missing
from wnba.scraping import injuries as espn
from wnba.scraping import official_injuries as oi

logger = logging.getLogger(__name__)

REPORT_MODES = ("archive", "none", "logged")
# Props logged before this date were stored at full strength (AUDIT 2.4 correction).
FULL_STRENGTH_BEFORE = date(2026, 10, 7)
REQUIRED_COLUMNS = ["game_date", "home", "away", "team", "player", "stat", "line", "over_odds",
                    "under_odds", "odds_at", "model_mean", "model_p_over", "actual", "result"]
NO_NAN = ["game_date", "home", "away", "team", "player", "stat", "line", "over_odds", "odds_at"]
OUTPUT_COLUMNS = ["game_date", "home", "away", "team", "player", "stat", "line", "over_odds",
                  "under_odds", "actual", "result", "model_mean", "model_p_over",
                  "replay_mean", "replay_p_over"]
CALIBRATION_BINS = [0, .2, .3, .4, .5, .6, .7, .8, 1.0]


# --------------------------------------------------------------------------
# the log
# --------------------------------------------------------------------------
def _pick_time(text: str) -> datetime:
    at = datetime.fromisoformat(text)
    if at.tzinfo is None:
        raise ValueError(f"odds_at without a time zone: {text!r}")
    return at


def load_log(path: Path = props_log.LOG_PATH) -> pd.DataFrame:
    """The props log, checked; adds `picked_at` (odds_at as a datetime)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"props log not found: {path}")
    missing = [c for c in REQUIRED_COLUMNS if c not in pd.read_csv(path, nrows=0).columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    df = props_log.read_log(path)
    empty = [c for c in NO_NAN if df[c].isna().any()]
    if empty:
        raise ValueError(f"{path.name} has empty values in: {empty}")
    # a ladder rung and the over/under at the same line are two different props
    key = df[["game_date", "player", "stat", "line"]].assign(ladder=df["under_odds"].isna())
    if key.duplicated().any():
        raise ValueError(f"{path.name} has duplicate props:\n{key[key.duplicated()].head()}")
    return df.assign(picked_at=[_pick_time(s) for s in df["odds_at"]])


def kind_of(df: pd.DataFrame) -> pd.Series:
    """'ladder' (one price, no under) or 'over/under'."""
    return pd.Series(np.where(df["under_odds"].isna(), "ladder", "over/under"), index=df.index)


# --------------------------------------------------------------------------
# the replay
# --------------------------------------------------------------------------
def _game_inputs(db, report: str, game_date: date, at: datetime, names: dict, official_path, espn_path):
    """(injury report, play rates) for one game, as they were at time `at`."""
    if report == "none" or (report == "logged" and game_date < FULL_STRENGTH_BEFORE):
        return None, None
    listed = oi.archived_report(game_date, at, names, official_path, espn_path)
    # Games finished by the day of the pick: their outcomes were known by then.
    rates = oi.measure_play_rates(db, official_path, as_of=min(game_date, at.astimezone(oi.ET).date()))
    return listed, rates


def replay(log: pd.DataFrame, report: str = "archive", official_path: Path = oi.ARCHIVE_PATH,
           espn_path: Path = espn.ARCHIVE_PATH) -> pd.DataFrame:
    """One row per logged prop with replay_mean and replay_p_over. A player the
    projection does not contain keeps NaN there and is counted by print_summary."""
    if report not in REPORT_MODES:
        raise ValueError(f"report must be one of {REPORT_MODES}, got {report!r}")
    frames: List[pd.DataFrame] = []
    db = SessionLocal()
    try:
        names = espn.team_abbreviations(db)
        for (game, home, away), rows in log.groupby(["game_date", "home", "away"], sort=True):
            game_date = date.fromisoformat(game)
            at = min(rows["picked_at"])
            listed, rates = _game_inputs(db, report, game_date, at, names, official_path, espn_path)
            res = props.project_game(home, away, game_date, listed, rates, as_of=game_date)
            sources = "no report" if listed is None else dict(listed["source"].value_counts())
            logger.info("%s %s@%s: %d props, report before %s: %s", game, away, home, len(rows),
                        at.isoformat(timespec="minutes"), sources)

            projected = {(r["team"], r["athlete_name"].lower()): r for _, r in res.iterrows()}
            models = res.attrs["models"]
            means, overs = [], []
            for r in rows.itertuples():
                found = projected.get((r.team, r.player.lower()))
                if found is None:
                    logger.warning("%s: %s (%s) is not in the projection", game, r.player, r.team)
                    means.append(np.nan)
                    overs.append(np.nan)
                    continue
                mean = float(found[f"proj_{r.stat}"])
                means.append(mean)
                overs.append(models[r.stat].p_over(mean, r.line))
            frames.append(rows.assign(replay_mean=means, replay_p_over=overs))
    finally:
        db.close()
    return pd.concat(frames, ignore_index=True)[OUTPUT_COLUMNS]


# --------------------------------------------------------------------------
# the summary: same rules as props_log.report
# --------------------------------------------------------------------------
def settled(df: pd.DataFrame) -> pd.DataFrame:
    """Props that count: decided over or under (no void, no push) and projected."""
    return df[df["result"].isin(["over", "under"]) & df["replay_p_over"].notna()]


def score(df: pd.DataFrame) -> dict:
    live = settled(df)
    y = (live["result"] == "over").to_numpy(dtype=float)
    p = live["replay_p_over"].to_numpy(dtype=float)
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return {"n": len(live),
            "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
            "brier": float(np.mean((p - y) ** 2)),
            "mean_p_over": float(p.mean()), "over_rate": float(y.mean())}


def _book(df: pd.DataFrame, side_of: Callable) -> dict:
    """1 unit per prop at the logged odds. A ladder has no under to back."""
    n = won = 0
    units = 0.0
    for r in settled(df).itertuples():
        side = side_of(r)
        if side is None or (side == "under" and _missing(r.under_odds)):
            continue
        odds = r.over_odds if side == "over" else r.under_odds
        hit = r.result == side
        n += 1
        won += hit
        units += (odds - 1) if hit else -1.0
    return {"n": n, "won": won, "units": units}


def units_favoured(df: pd.DataFrame) -> dict:
    return _book(df, lambda r: "over" if r.replay_p_over >= 0.5 else "under")


def units_positive_ev(df: pd.DataFrame) -> dict:
    def side(r):
        best, ev = _ev(r.replay_p_over, r.over_odds, r.under_odds)
        return best if ev > 0 else None
    return _book(df, side)


def calibration(df: pd.DataFrame) -> pd.DataFrame:
    live = settled(df)
    table = (live.assign(bucket=pd.cut(live["replay_p_over"], CALIBRATION_BINS, include_lowest=True),
                         over=(live["result"] == "over").astype(float))
             .groupby("bucket", observed=True)
             .agg(n=("over", "size"), predicted=("replay_p_over", "mean"), actual=("over", "mean"))
             .reset_index())
    return table


def reproduction(df: pd.DataFrame) -> dict:
    """How close replay_mean is to the logged model_mean, in the stat's own units."""
    both = df[df["replay_mean"].notna() & df["model_mean"].notna()]
    diff = (both["replay_mean"] - both["model_mean"]).abs()
    return {"n": len(both), "median_abs_diff": float(diff.median()), "within_1": float((diff <= 1.0).mean())}


def _book_line(label: str, b: dict) -> str:
    return f"  {label:30} {b['won']}-{b['n'] - b['won']}  {b['units']:+.2f} units"


def _block(title: str, df: pd.DataFrame) -> None:
    if settled(df).empty:
        print(f"\n{title}: nothing settled")
        return
    s = score(df)
    print(f"\n{title}: {s['n']} settled props")
    print(f"  log loss {s['log_loss']:.4f}   Brier {s['brier']:.4f}   "
          f"over rate {s['over_rate']:.1%} vs mean P(over) {s['mean_p_over']:.1%}")
    print(_book_line("favoured side", units_favoured(df)))
    print(_book_line("positive-EV only", units_positive_ev(df)))


def print_summary(df: pd.DataFrame, show_reproduction: bool = False) -> None:
    missing = int(df["replay_mean"].isna().sum())
    print(f"props {len(df)}   void {int((df['result'] == 'void').sum())}   "
          f"push {int((df['result'] == 'push').sum())}   not projected: {missing}")
    _block("ALL", df)
    if not settled(df).empty:
        print("\nCALIBRATION of P(over)")
        for r in calibration(df).itertuples():
            print(f"  {str(r.bucket):16} n={r.n:5d}  predicted {r.predicted:5.1%}  actual {r.actual:5.1%}")
    kinds = kind_of(df)
    for kind in sorted(set(kinds)):
        _block(kind, df[kinds == kind])
    for stat in sorted(set(df["stat"])):
        _block(stat, df[df["stat"] == stat])
    if show_reproduction:
        print_reproduction(df)


def print_reproduction(df: pd.DataFrame) -> None:
    r = reproduction(df)
    print(f"\nREPRODUCTION of the logged model_mean: {r['n']} props, median |difference| "
          f"{r['median_abs_diff']:.2f}, {r['within_1']:.1%} within 1.0")
    print(f"  {'game':28} {'props':>5} {'median':>7} {'within 1':>9}")
    for (game, home, away), rows in df.groupby(["game_date", "home", "away"], sort=True):
        g = reproduction(rows)
        print(f"  {game} {away}@{home:17} {g['n']:5d} {g['median_abs_diff']:7.2f} {g['within_1']:9.1%}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Recompute the props model on logged props, as of their date.")
    ap.add_argument("--out", type=Path, required=True, help="CSV to write, e.g. data/replay_frozen.csv")
    ap.add_argument("--log", type=Path, default=props_log.LOG_PATH, help="props log to read (never written)")
    ap.add_argument("--report", choices=REPORT_MODES, default="archive")
    ap.add_argument("--from", dest="start", type=date.fromisoformat)
    ap.add_argument("--to", dest="end", type=date.fromisoformat)
    args = ap.parse_args(argv)
    if Path(args.out).resolve() == Path(args.log).resolve():
        raise SystemExit("--out must not be the props log")

    log = load_log(args.log)
    if args.start:
        log = log[log["game_date"] >= args.start.isoformat()]
    if args.end:
        log = log[log["game_date"] <= args.end.isoformat()]
    if log.empty:
        raise SystemExit("no logged props in that date range")
    out = replay(log, report=args.report)
    write_csv(out, args.out)
    print(f"report: {args.report}   wrote {args.out}\n")
    print_summary(out, show_reproduction=args.report == "logged")


if __name__ == "__main__":
    main()
