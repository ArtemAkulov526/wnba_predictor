"""Real bets: stakes, money and drawdown. The other logs score every pick at 1 unit.

One row per bet in data/bets.csv. A bet links to rows of the prediction and props logs by key,
never by a copy, so results come from those logs: `settle` reads them each time, and a corrected
grade flows through. parlays.csv and live_bets.csv stay as they are (paper and live picks).

A void leg is removed and the odds repriced, as bookmakers do. A payout entered by hand (the money
received, after any tax withheld) beats the calculated one. A cash-out is final.

Usage:
    python -m wnba.ml.bets add --date 2026-10-26 --bookmaker ggbet --kind single --stake 10 --odds 1.79 \\
        --game GSV,ATL,GSV,1.79
    python -m wnba.ml.bets add --date 2026-10-26 --bookmaker ggbet --kind parlay --stake 10 --odds 3.4 \\
        --game GSV,ATL,GSV,1.79 --prop "Angel Reese,reb,9.5,over,1.9"
    python -m wnba.ml.bets add ... --game GSV,ATL,GSV,1.79,2026-10-24     # a leg on another date than --date
    python -m wnba.ml.bets add ... --kind parlay --odds 3.4 --parlay 7   # the legs of parlay 7 in parlays.csv
    python -m wnba.ml.bets settle                     # from the logs
    python -m wnba.ml.bets payout --id 3 --amount 16.5
    python -m wnba.ml.bets cashout --id 3 --amount 14
    python -m wnba.ml.bets report
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import List, Optional

import pandas as pd

from wnba.csvio import write_csv
from wnba.ml import parlays, props_log, tracking
from wnba.paths import DATA_DIR

BETS_PATH = DATA_DIR / "bets.csv"
KINDS = ("single", "parlay", "live", "builder")
COLUMNS = ["id", "bet_date", "bookmaker", "kind", "stake", "currency", "odds", "legs", "status",
           "settled_odds", "payout", "cashout", "profit", "parlay_id"]
NUMERIC = ["stake", "odds", "settled_odds", "payout", "cashout", "profit"]


def game_leg(game_date: str, home: str, away: str, pick: str, odds: float) -> dict:
    return {"type": "game", "date": game_date, "home": home, "away": away, "pick": pick, "odds": odds}


def prop_leg(game_date: str, player: str, stat: str, line: float, side: str, odds: float) -> dict:
    return {"type": "prop", "date": game_date, "player": player, "stat": stat, "line": line, "side": side, "odds": odds}


def parlay_legs(parlay_id: str, parlay_path: Path, team_log: Path, props_path: Path) -> List[dict]:
    """The legs of a logged parlay (parlays.csv), each at the odds its pick was logged at."""
    rows = parlays.read_parlays(parlay_path)
    rows = rows[rows["parlay_id"] == str(parlay_id)]
    if rows.empty:
        raise ValueError(f"no parlay with id {parlay_id} in {Path(parlay_path).name}")
    logged = parlays.user_legs(rows.iloc[0]["dates"].split(";"), team_log=team_log, props_path=props_path)
    odds = {} if logged.empty else dict(zip(logged["leg"], logged["odds"]))
    legs = []
    for key in rows.iloc[0]["legs"].split("|"):
        if key not in odds:
            raise ValueError(f"parlay {parlay_id}: leg not among the logged picks: {key}")
        kind, day, *rest = key.split(":")
        if kind == "game":
            game, pick = rest
            away, home = game.split("@")
            legs.append(game_leg(day, home, away, pick, float(odds[key])))
        else:
            player, stat, line, side = rest
            legs.append(prop_leg(day, player, stat, float(line), side, float(odds[key])))
    return legs


def read_bets(path: Path = BETS_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["id"] = df["id"].astype(int)
    return df[COLUMNS]


def add_bet(path: Path, bet_date: date, bookmaker: str, kind: str, stake: float, odds: float, legs: List[dict],
            currency: str = "UAH", parlay_id: Optional[str] = None) -> int:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if stake <= 0:
        raise ValueError("stake must be above 0")
    if odds <= 1.0:
        raise ValueError("odds must be above 1.0")
    if not legs:
        raise ValueError("a bet needs at least one leg")
    df = read_bets(path)
    new_id = int(df["id"].max()) + 1 if len(df) else 1
    row = {"id": new_id, "bet_date": bet_date.isoformat(), "bookmaker": bookmaker, "kind": kind, "stake": stake,
           "currency": currency, "odds": odds, "legs": json.dumps(legs, ensure_ascii=False), "status": "pending",
           "parlay_id": parlay_id}
    new = pd.DataFrame([{c: row.get(c) for c in COLUMNS}])
    write_csv(new if df.empty else pd.concat([df, new], ignore_index=True), path)
    return new_id


def _set(path: Path, bet_id: int, column: str, value: float) -> None:
    df = read_bets(path)
    if not (df["id"] == bet_id).any():
        raise ValueError(f"no bet with id {bet_id}")
    df.loc[df["id"] == bet_id, column] = value
    write_csv(df, path)


def record_payout(path: Path, bet_id: int, amount: float) -> None:
    _set(path, bet_id, "payout", amount)


def cash_out(path: Path, bet_id: int, amount: float) -> None:
    _set(path, bet_id, "cashout", amount)


def _leg_result(leg: dict, team: pd.DataFrame, props: pd.DataFrame) -> str:
    """'won', 'lost', 'void' or 'pending', read from the logs. A leg not in them raises."""
    if leg["type"] == "game":
        row = team[(team["game_date"] == leg["date"]) & (team["home"] == leg["home"]) & (team["away"] == leg["away"])]
        if row.empty:
            raise ValueError(f"leg not in the prediction log: {leg['date']} {leg['away']}@{leg['home']}")
        won = row.iloc[0]["home_won"]
        if pd.isna(won):
            return "pending"
        return "won" if bool(won) == (leg["pick"] == leg["home"]) else "lost"
    row = props[(props["game_date"] == leg["date"]) & (props["player"].str.lower() == leg["player"].lower())
                & (props["stat"] == leg["stat"]) & ((props["line"] - leg["line"]).abs() < 1e-9)]
    if row.empty:
        raise ValueError(f"leg not in the props log: {leg['date']} {leg['player']} {leg['stat']} {leg['line']}")
    result = row.iloc[0]["result"]
    if result is None or pd.isna(result):
        return "pending"
    if result in ("void", "push"):
        return "void"
    return "won" if result == leg["side"] else "lost"


def _settled(row, team: pd.DataFrame, props: pd.DataFrame) -> dict:
    if pd.notna(row.cashout):
        return {"status": "cashed out", "settled_odds": None, "profit": round(row.cashout - row.stake, 2)}
    legs = json.loads(row.legs)
    results = [_leg_result(leg, team, props) for leg in legs]
    if "lost" in results:
        return {"status": "lost", "settled_odds": None, "profit": -row.stake}
    if "pending" in results:
        return {"status": "pending", "settled_odds": None, "profit": None}
    if all(r == "void" for r in results):
        return {"status": "void", "settled_odds": None, "profit": 0.0}
    # No void leg: the odds taken stand. With one: the product of the legs that remain.
    odds = row.odds
    if "void" in results:
        odds = 1.0
        for leg, result in zip(legs, results):
            if result == "won":
                odds *= leg["odds"]
    money = row.payout if pd.notna(row.payout) else row.stake * odds
    return {"status": "won", "settled_odds": round(odds, 4), "profit": round(money - row.stake, 2)}


def settle_all(path: Path = BETS_PATH, team_log: Path = tracking.LOG_PATH, props_path: Path = props_log.LOG_PATH) -> int:
    """Settle every bet from the logs, afresh, so a corrected grade flows through."""
    df = read_bets(path)
    team, props = tracking.read_log(team_log), props_log.read_log(props_path)
    for c in ("status",):
        df[c] = df[c].astype(object)
    done = 0
    for r in df.itertuples():
        result = _settled(r, team, props)
        for column, value in result.items():
            df.at[r.Index, column] = value
        done += result["status"] != "pending"
    write_csv(df, path)
    return done


def _totals(rows: pd.DataFrame) -> dict:
    staked = float(rows["stake"].sum())
    profit = float(rows["profit"].sum())
    return {"n": len(rows), "staked": staked, "profit": round(profit, 2), "per_unit": profit / staked if staked else 0.0}


def summary(df: pd.DataFrame) -> dict:
    """Settled bets (void ones count no stake): money and per unit staked, by kind and bookmaker,
    and the largest fall from a peak, in bet order."""
    done = df[df["profit"].notna() & (df["status"] != "void")]
    running = done["profit"].cumsum()
    peak = running.cummax().clip(lower=0.0)
    return {**_totals(done), "drawdown": round(float((peak - running).max()), 2) if len(done) else 0.0,
            "by_kind": {k: _totals(g) for k, g in done.groupby("kind")},
            "by_bookmaker": {k: _totals(g) for k, g in done.groupby("bookmaker")},
            "pending": int((df["status"] == "pending").sum())}


def report(path: Path = BETS_PATH) -> None:
    df = read_bets(path)
    if df.empty:
        print(f"no bets yet ({path})")
        return
    for currency, rows in df.groupby("currency"):
        s = summary(rows)
        print(f"{currency}: {s['n']} settled, {s['pending']} pending   staked {s['staked']:.2f}   "
              f"profit {s['profit']:+.2f}   per unit {s['per_unit']:+.1%}   largest drawdown {s['drawdown']:.2f}")
        for title, block in (("by kind", s["by_kind"]), ("by bookmaker", s["by_bookmaker"])):
            print(f"  {title}")
            for key, t in block.items():
                print(f"    {key:12} {t['n']:3d} bets   staked {t['staked']:8.2f}   profit {t['profit']:+8.2f}   {t['per_unit']:+.1%}")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Real bets ledger.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--date", type=date.fromisoformat, required=True, help="US date of the game(s); a leg can name its own")
    a.add_argument("--bookmaker", required=True)
    a.add_argument("--kind", choices=KINDS, required=True)
    a.add_argument("--stake", type=float, required=True)
    a.add_argument("--currency", default="UAH")
    a.add_argument("--odds", type=float, required=True, help="the odds taken for the whole bet")
    a.add_argument("--game", action="append", default=[], help="HOME,AWAY,PICK,ODDS[,DATE]")
    a.add_argument("--prop", action="append", default=[], help="PLAYER,STAT,LINE,SIDE,ODDS[,DATE]")
    a.add_argument("--parlay", metavar="ID", help="take the legs of this parlay in parlays.csv, instead of --game/--prop")
    for name in ("payout", "cashout"):
        p = sub.add_parser(name)
        p.add_argument("--id", type=int, required=True)
        p.add_argument("--amount", type=float, required=True)
    sub.add_parser("settle")
    sub.add_parser("report")
    args = ap.parse_args(argv)
    if args.cmd == "add":
        if args.parlay and (args.game or args.prop):
            raise ValueError("--parlay already gives the legs: leave out --game and --prop")
        if args.parlay and args.kind not in ("parlay", "builder"):
            raise ValueError(f"--parlay needs --kind parlay or builder, got {args.kind!r}")
        legs = (parlay_legs(args.parlay, parlays.PARLAY_PATH, tracking.LOG_PATH, props_log.LOG_PATH)
                if args.parlay else [])

        def leg_day(own: List[str]) -> str:
            return date.fromisoformat(own[0].strip()).isoformat() if own else args.date.isoformat()

        for text in args.game:
            home, away, pick, odds, *own = text.split(",", 4)
            legs.append(game_leg(leg_day(own), home.upper(), away.upper(), pick.upper(), float(odds)))
        for text in args.prop:
            player, stat, line, side, odds, *own = text.split(",", 5)
            legs.append(prop_leg(leg_day(own), player, props_log.norm_stat(stat), float(line), side.lower(), float(odds)))
        print("bet", add_bet(BETS_PATH, args.date, args.bookmaker, args.kind, args.stake, args.odds, legs, args.currency,
                              args.parlay))
    elif args.cmd == "payout":
        record_payout(BETS_PATH, args.id, args.amount)
    elif args.cmd == "cashout":
        cash_out(BETS_PATH, args.id, args.amount)
    elif args.cmd == "settle":
        print("settled", settle_all())
    else:
        report()


if __name__ == "__main__":
    main()
