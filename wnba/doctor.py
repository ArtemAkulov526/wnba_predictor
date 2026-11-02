"""Is the data fresh? Box scores lag by days at times, and predictions then use stale data
without saying so.

Compares game_logs and player_game_logs with the games ESPN shows as completed over the
last two weeks, and on a game day the age of the injury reports and the odds. Warning only:
it never stops a command.

    python -m wnba.doctor
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Iterable, List, Optional, Set, Tuple

import pandas as pd
import requests
from sqlalchemy.exc import SQLAlchemyError

from wnba.dates import us_today
from wnba.paths import DATA_DIR

ESPN_API = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba"
LOOK_BACK_DAYS = 14
GAME_SEASON_TYPES = (2, 3)           # ESPN: regular season and playoffs; game_logs holds nothing else
NOT_TEAM_GAMES = ("ALLSTAR", "CC")   # marked regular season, but game_logs doesn't hold them
MAX_AGE = pd.Timedelta(hours=24)
Game = Tuple[str, str, str]          # game date, home, away


def _label(game: Game) -> str:
    return f"{game[0]} {game[2]}@{game[1]}"


def freshness_lines(completed: Iterable[Game], game_log_games: Set[Game], player_log_games: Set[Game],
                    games_today: Iterable[Game], official_report: Optional[pd.Timestamp],
                    espn_report: Optional[pd.Timestamp], odds_fetch: Optional[pd.Timestamp],
                    now: pd.Timestamp) -> List[str]:
    """What is out of date, one line each; one 'all fresh' line when nothing is."""
    lines = []
    for table, have in (("game_logs", game_log_games), ("player_game_logs", player_log_games)):
        missing = [g for g in completed if g not in have]
        if missing:
            lines.append(f"WARNING: {table} is missing completed games: " + ", ".join(_label(g) for g in missing))
    if list(games_today):
        for name, when in (("official injury report", official_report), ("ESPN injury report", espn_report),
                           ("ESPN odds", odds_fetch)):
            if when is None:
                lines.append(f"WARNING: no {name} on file, and there are games today")
            elif now - when > MAX_AGE:
                lines.append(f"WARNING: the latest {name} is {(now - when).total_seconds() / 3600:.0f} hours old, "
                             "and there are games today")
    return lines or ["data check: all fresh"]


def _board_games(day: str, completed: Optional[bool]) -> List[Game]:
    """One US date's games. ESPN's WNBA scoreboard answers 400 to a date range."""
    from wnba.scraping.player_logs import ABBR_ALIASES
    board = requests.get(f"{ESPN_API}/scoreboard", params={"dates": day.replace("-", "")}, timeout=20)
    board.raise_for_status()
    out = []
    for event in board.json().get("events", []):
        if event.get("season", {}).get("type", GAME_SEASON_TYPES[0]) not in GAME_SEASON_TYPES:
            continue
        comp = event["competitions"][0]
        if comp.get("type", {}).get("abbreviation") in NOT_TEAM_GAMES:
            continue
        if completed is not None and bool(comp["status"]["type"]["completed"]) != completed:
            continue
        side = {c["homeAway"]: ABBR_ALIASES.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
                for c in comp["competitors"]}
        out.append((day, side["home"], side["away"]))
    return out


def _latest(path, column: str, utc_format: Optional[str] = None) -> Optional[pd.Timestamp]:
    if not path.exists():
        return None
    values = pd.read_csv(path, usecols=[column], dtype=str, keep_default_na=False)[column]
    values = values[values != ""]
    if values.empty:
        return None
    if utc_format:
        return pd.to_datetime(values, format=utc_format).dt.tz_localize("America/New_York", ambiguous="NaT",
                                                                        nonexistent="NaT").max().tz_convert("UTC")
    return pd.to_datetime(values, utc=True, format="ISO8601").max()


def gather() -> dict:
    """Everything freshness_lines needs, from ESPN, the database and the archives."""
    from wnba.db import SessionLocal
    today = us_today()
    days = [(today - timedelta(days=i)).isoformat() for i in range(LOOK_BACK_DAYS, -1, -1)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        completed = [g for games in pool.map(lambda day: _board_games(day, True), days) for g in games]
    db = SessionLocal()
    try:
        since = days[0]
        team_games = pd.read_sql("""SELECT to_char(g.date,'YYYY-MM-DD') d, h.abbreviation home, a.abbreviation away
                                    FROM game_logs g JOIN teams h ON h.id = g.team_id JOIN teams a ON a.id = g.opponent_id
                                    WHERE g.date >= %(d)s AND g.is_home""", db.bind, params={"d": since})
        player_games = pd.read_sql("""SELECT DISTINCT to_char(p.date,'YYYY-MM-DD') d, t.abbreviation team
                                      FROM player_game_logs p JOIN teams t ON t.id = p.team_id
                                      WHERE p.date >= %(d)s""", db.bind, params={"d": since})
    finally:
        db.close()
    played = set(zip(player_games["d"], player_games["team"]))
    return dict(completed=completed,
                game_log_games=set(zip(team_games["d"], team_games["home"], team_games["away"])),
                player_log_games={g for g in completed if (g[0], g[1]) in played and (g[0], g[2]) in played},
                games_today=_board_games(today.isoformat(), None),
                official_report=_latest(DATA_DIR / "official_injury_reports.csv", "report_time", "%Y-%m-%d_%I_%M%p"),
                espn_report=_latest(DATA_DIR / "injury_reports.csv", "first_seen_at"),
                odds_fetch=_latest(DATA_DIR / "espn_odds.csv", "fetched_at"),
                now=pd.Timestamp.now(tz="UTC"))


def warn_if_stale() -> None:
    """Print the check's result. A failed check is said out loud, and the command goes on."""
    try:
        lines = freshness_lines(**gather())
    except (requests.RequestException, SQLAlchemyError, KeyError, TypeError, ValueError, OSError) as exc:
        # A failed network call, a changed ESPN payload or a database error must not stop the
        # command this check is printed by. It is said out loud instead.
        lines = [f"data check: could not check ({type(exc).__name__}: {exc}); data may be stale"]
    print("\n".join(lines))


if __name__ == "__main__":
    warn_if_stale()
