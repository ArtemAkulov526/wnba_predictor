"""The league's official WNBA injury report, parsed from its PDFs.

How it is reached: https://www.wnba.com/wnba-injury-report is only an index,
filled in by JavaScript and behind bot protection. The PDFs it links to live on
a separate host that robots.txt allows (`/referee/wnba_injury/`, Crawl-Delay 1),
under a fixed name per 15-minute slot, US Eastern time:

    https://ak-static.cms.nba.com/referee/wnba_injury/Injury-Report_2026-09-21_02_00PM.pdf

So this module builds the URL for a slot directly and never touches the
protected page. Old slots stay hosted: the whole 2026 season is available from
2026-05-07 (nothing earlier exists at this address).

Compared with ESPN (wnba.scraping.injuries): these are the statuses teams file
with the league for a specific game (Out / Doubtful / Questionable / Probable),
so there are no stale comments to second-guess. Long-term absences (e.g. Azzi
Fudd, out for the season) are NOT listed -- harmless, since a player out for
weeks has ~0 recent minutes share. Teams that have not filed yet appear as
"NOT YET SUBMITTED"; for those, fall back to ESPN.

Usage:
    python -m wnba.scraping.official_injuries                    # latest report
    python -m wnba.scraping.official_injuries --backfill 2026-05-07 2026-09-21
"""
from __future__ import annotations

import argparse
import io
import logging
import re
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from wnba.ml.names import find_player
from wnba.paths import DATA_DIR
from wnba.csvio import write_csv

logger = logging.getLogger(__name__)

BASE_URL = "https://ak-static.cms.nba.com/referee/wnba_injury/Injury-Report_{}.pdf"
ARCHIVE_PATH = DATA_DIR / "official_injury_reports.csv"
ET = ZoneInfo("America/New_York")      # same zone as wnba.dates
CRAWL_DELAY = 1.0          # robots.txt Crawl-Delay on ak-static.cms.nba.com
USER_AGENT = "Mozilla/5.0 (wnba_predictor; personal research)"

COLUMNS = ["report_time", "game_date", "game_time", "matchup", "team_name",
           "player", "status", "reason"]


# --------------------------------------------------------------------------
# URLs and download
# --------------------------------------------------------------------------
def slot_name(ts: datetime) -> str:
    """Eastern-time datetime -> '2026-09-21_02_00PM' (rounded down to 15 min)."""
    ts = ts.replace(minute=ts.minute - ts.minute % 15, second=0, microsecond=0)
    return ts.strftime("%Y-%m-%d_%I_%M%p")


def download(slot: str) -> Optional[bytes]:
    """PDF bytes for a slot, or None if that slot does not exist."""
    req = urllib.request.Request(BASE_URL.format(slot), headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):          # the host answers 403 for missing files
            return None
        raise
    finally:
        time.sleep(CRAWL_DELAY)
    return body if body[:5] == b"%PDF-" else None


def latest_report(now: Optional[datetime] = None,
                  look_back_hours: int = 6) -> Optional[tuple[str, bytes]]:
    """Most recent published slot at or before `now` (Eastern)."""
    now = (now or datetime.now(ET)).astimezone(ET)
    for i in range(look_back_hours * 4):
        slot = slot_name(now - timedelta(minutes=15 * i))
        body = download(slot)
        if body:
            return slot, body
    return None


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------
HEADERS = [("Game", "Date", "game_date"), ("Game", "Time", "game_time"),
           ("Matchup", None, "matchup"), ("Team", None, "team_name"),
           ("Player", "Name", "player"), ("Current", "Status", "status"),
           ("Reason", None, "reason")]


def _column_starts(words: List[dict]) -> Optional[List[tuple[float, str]]]:
    """x-position where each column starts, read from the header row."""
    starts = []
    for first, second, name in HEADERS:
        hits = [w for w in words if w["text"] == first]
        if second:
            hits = [w for w in hits if any(v["text"] == second and abs(v["top"] - w["top"]) < 2
                                           and 0 < v["x0"] - w["x1"] < 10 for v in words)]
        if not hits:
            return None
        starts.append((min(h["x0"] for h in hits), name))
    return sorted(starts)


def parse_pdf(body: bytes, report_time: str = "") -> pd.DataFrame:
    """Official injury report PDF -> one row per listed player.

    pdfplumber's table extraction returns only the header on these files, and
    plain text glues words together ("AtlantaDream"), so rows are rebuilt
    from word positions: each word goes to the column whose header starts at
    or left of it. Date, time, matchup and team are printed only when they
    change, so they carry forward to the rows below.
    """
    import pdfplumber

    rows: List[dict] = []
    carry = {"game_date": None, "game_time": None, "matchup": None, "team_name": None}
    with pdfplumber.open(io.BytesIO(body)) as pdf:
        for page in pdf.pages:
            words = page.extract_words(x_tolerance=1.5, keep_blank_chars=False)
            starts = _column_starts(words)
            if starts is None:
                continue
            header_top = min(w["top"] for w in words if w["text"] == "Reason")
            lines: dict = {}
            for w in words:
                if w["top"] <= header_top + 2:
                    continue
                lines.setdefault(round(w["top"]), []).append(w)

            for top in sorted(lines):
                cells = {name: [] for _, name in starts}
                for w in sorted(lines[top], key=lambda w: w["x0"]):
                    col = starts[0][1]
                    for x, name in starts:
                        if w["x0"] >= x - 3:
                            col = name
                    cells[col].append(w["text"])
                cell = {k: " ".join(v) for k, v in cells.items()}
                full = " ".join(v for v in cell.values() if v)
                if re.match(r"Page\s*\d+\s*of\s*\d+", full):
                    continue                          # footer

                context = any(cell[k] for k in carry)
                if not context and not cell["player"] and not cell["status"]:
                    if cell["reason"] and rows:       # wrapped reason text
                        rows[-1]["reason"] = " ".join(
                            x for x in (rows[-1]["reason"], cell["reason"]) if x)
                    continue

                for k in carry:
                    if cell[k]:
                        carry[k] = cell[k]
                        if k == "game_date":          # new date resets the rest
                            carry.update(game_time=None, matchup=None, team_name=None)
                        if k == "matchup":
                            carry["team_name"] = None

                player, status = cell["player"], cell["status"]
                if "NOT YET SUBMITTED" in full.upper():
                    player, status = None, "Not Yet Submitted"
                    cell["reason"] = ""
                elif not player and not status:
                    continue                          # context-only line
                elif "," in player:                   # "Copper, Kahleah" -> "Kahleah Copper"
                    last, first = [s.strip() for s in player.split(",", 1)]
                    player = f"{first} {last}"
                rows.append({"report_time": report_time, **carry, "player": player,
                             "status": status, "reason": cell["reason"] or None})

    df = pd.DataFrame(rows, columns=COLUMNS)
    if not df.empty:
        df["game_date"] = pd.to_datetime(df["game_date"], format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
    return df


# --------------------------------------------------------------------------
# archive
# --------------------------------------------------------------------------
def archive(df: pd.DataFrame, path: Path = ARCHIVE_PATH) -> int:
    """Append parsed rows, skipping rows already stored for the same report."""
    if df.empty:
        return 0
    path = Path(path)
    old = (pd.read_csv(path, dtype=str, keep_default_na=False)
           if path.exists() else pd.DataFrame(columns=COLUMNS))
    new = df.fillna("").astype(str)
    key = ["report_time", "game_date", "team_name", "player", "status"]
    seen = set(map(tuple, old[key].values.tolist()))
    new = new[[tuple(r) not in seen for r in new[key].values.tolist()]]
    if new.empty:
        return 0
    write_csv(pd.concat([old, new], ignore_index=True), path)
    return len(new)


def backfill(start: date, end: date, slot_time: str = "12_00PM") -> None:
    """One report per day, taken at `slot_time` Eastern -- before nearly every
    tip-off, so it records pre-game status. Falls back a few slots if that
    exact file is missing. Days with no games have no report and are skipped."""
    fallback = ["12_00PM", "11_45AM", "11_30AM", "12_15PM", "12_30PM"]
    order = [slot_time] + [s for s in fallback if s != slot_time]
    day, added, found = start, 0, 0
    while day <= end:
        for s in order:
            slot = f"{day.isoformat()}_{s}"
            body = download(slot)
            if body:
                added += archive(parse_pdf(body, slot))
                found += 1
                break
        day += timedelta(days=1)
    logger.info("backfill %s..%s: %d daily reports, %d new rows -> %s", start, end, found, added, ARCHIVE_PATH)


# --------------------------------------------------------------------------
# how often each status actually plays
# --------------------------------------------------------------------------
# Measured on the 2026 season: 1,105 official listings checked against box
# scores (164 of 170 listed players matched by name; the rest never played
# for that team). Used when the archive or database is unavailable.
DEFAULT_PLAY_RATES = {"Out": 0.01, "Doubtful": 0.07, "Questionable": 0.42,
                      "Probable": 0.87, "Available": 1.0}


def measure_play_rates(db, path: Path = ARCHIVE_PATH, as_of: Optional[date] = None) -> dict:
    """P(played | status) from the archive joined to player box scores.

    The latest pre-game listing per player-game is used. Box scores often omit
    a player who sat, so a listed name missing from that game's box (wnba.ml.names)
    counts as sat if it's on any of that team's boxes that season. A name on none
    of them can't be judged, so it is left out, and the number left out is printed.
    Rates are smoothed with one played and one sat pseudo-observation, so small
    groups (Doubtful) are not pinned to exactly 0 or 1. With `as_of`, only games
    and boxes strictly before that date count, for replaying past games.
    """
    path = Path(path)
    if not path.exists():
        return dict(DEFAULT_PLAY_RATES)
    rep = pd.read_csv(path)
    rep = rep[rep["player"].notna() & rep["status"].isin(list(DEFAULT_PLAY_RATES))]
    if as_of is not None:
        rep = rep[rep["game_date"] < as_of.isoformat()]
    if rep.empty:
        return dict(DEFAULT_PLAY_RATES)
    rep["rt"] = pd.to_datetime(rep["report_time"], format="%Y-%m-%d_%I_%M%p", errors="coerce")
    rep = rep.sort_values("rt").drop_duplicates(["game_date", "team_name", "player"], keep="last")

    teams = pd.read_sql("SELECT id AS team_id, name AS team_name FROM teams", db.bind)
    logs = pd.read_sql("SELECT date, team_id, athlete_name, minutes FROM player_game_logs "
                       "WHERE date >= %(d)s", db.bind, params={"d": rep["game_date"].min()})
    logs["game_date"] = logs["date"].astype(str)
    if as_of is not None:
        logs = logs[logs["game_date"] < as_of.isoformat()].copy()
    if logs.empty:
        return dict(DEFAULT_PLAY_RATES)
    logs["played"] = pd.to_numeric(logs["minutes"], errors="coerce").fillna(0) > 0
    # minutes in that game by box-score name; a name can have one row per game at most
    box = {key: dict(zip(rows["athlete_name"], rows["played"]))
           for key, rows in logs.groupby(["game_date", "team_id"])}
    # who is on each team: seasons sit inside one calendar year
    logs["year"] = logs["game_date"].str[:4]
    on_team = {key: [n for n in rows["athlete_name"].unique() if isinstance(n, str)]
               for key, rows in logs.groupby(["year", "team_id"])}

    rep = rep.merge(teams, on="team_name", how="inner")
    rep = rep[[(d, t) in box for d, t in zip(rep["game_date"], rep["team_id"])]]

    counts = {}                                 # status -> [played, listed]
    excluded = 0
    for r in rep.itertuples(index=False):
        game = box[(r.game_date, r.team_id)]
        found = find_player(r.player, [n for n in game if isinstance(n, str)])
        if len(found) == 1:
            played = bool(game[found[0]])
        elif not found and find_player(r.player, on_team[(r.game_date[:4], r.team_id)]):
            played = False                      # on the team, not in this box: sat
        else:
            excluded += 1
            continue
        tally = counts.setdefault(r.status, [0, 0])
        tally[0] += played
        tally[1] += 1
    print(f"play rates: excluded {excluded} of {len(rep)} listings whose name is on none of that team's box scores this season")

    rates = dict(DEFAULT_PLAY_RATES)
    for status, (played, listed) in counts.items():
        if status != "Available":
            rates[status] = (played + 1) / (listed + 2)
    return rates


# --------------------------------------------------------------------------
# one report for a game date: official where filed, ESPN otherwise
# --------------------------------------------------------------------------
ESPN_TO_STATUS = {"out": "Out", "doubtful": "Doubtful", "questionable": "Questionable",
                  "probable": "Probable"}


def combined_report(db, game_date: date) -> pd.DataFrame:
    """Columns: team, player, status, source.

    Official statuses are used for every team that has filed for `game_date`.
    Teams marked NOT YET SUBMITTED, or missing from the official report, fall
    back to ESPN's listing (classified by wnba.scraping.injuries). Both raw
    reports are archived.
    """
    from wnba.scraping import injuries as espn

    off = pd.DataFrame(columns=COLUMNS)
    hit = latest_report()
    if hit is not None:
        slot, body = hit
        off = parse_pdf(body, slot)
        archive(off)

    live = espn.fetch_report(db)
    espn.archive(live)
    return combine_reports(off, live, espn.team_abbreviations(db), game_date)


def combine_reports(official: pd.DataFrame, espn_listing: pd.DataFrame, names: dict,
                    game_date: date) -> pd.DataFrame:
    """The combining rule itself: one official report plus ESPN's listing -> one
    report for `game_date`. `names` maps full team names to abbreviations."""
    from wnba.scraping import injuries as espn

    rows = []
    filed = set()
    off = official[official["game_date"] == game_date.isoformat()]
    for r in off.itertuples(index=False):
        team = names.get(r.team_name)
        if team is None or r.status == "Not Yet Submitted" or not r.player:
            continue
        filed.add(team)
        rows.append({"team": team, "player": r.player, "status": r.status,
                     "source": "official"})

    # A team that filed with nobody injured is absent from the official report,
    # so it falls back to ESPN here -- which can add players ESPN still lists
    # (e.g. GSV / Iliana Rupert through the 2026 playoffs). That is intended: such
    # ESPN-only listings were sometimes right.
    live = espn.with_availability(espn_listing, game_date)
    for r in live.itertuples(index=False):
        if r.team in filed:
            continue
        rows.append({"team": r.team, "player": r.player,
                     "status": ESPN_TO_STATUS[r.availability], "source": "espn"})
    return pd.DataFrame(rows, columns=["team", "player", "status", "source"])


def _read_archive(path: Path, required: List[str]) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"injury archive not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    return df


def archived_report(game_date: date, at: datetime, names: dict,
                    official_path: Path = ARCHIVE_PATH, espn_path: Optional[Path] = None) -> pd.DataFrame:
    """The report `combined_report` would have given at time `at`, from the archives.

    Reads only; no network. Official: the latest slot published strictly before
    `at` that lists this date (report_time is Eastern; slots compare as times,
    since "01_00PM" sorts before "11_15AM" as text). ESPN: the archive stores a
    day's full list once, then only the rows that change that day, so the list
    at `at` is the latest snapshot day with rows before `at`, with the last row
    before `at` per player. `at` must carry a time zone.
    """
    from wnba.scraping import injuries as espn

    if at.tzinfo is None:
        raise ValueError(f"`at` needs a time zone, got {at}")
    off = _read_archive(official_path, COLUMNS)
    # Both parses raise on a bad value. Slots compare on the Eastern wall clock.
    slots = pd.to_datetime(off["report_time"], format="%Y-%m-%d_%I_%M%p")
    known = (off["game_date"] == game_date.isoformat()) & (slots < pd.Timestamp(at.astimezone(ET).replace(tzinfo=None)))
    off = off[known & (slots == slots[known].max())]

    listing = _read_archive(espn_path or espn.ARCHIVE_PATH, espn.ARCHIVE_COLUMNS)
    seen = pd.to_datetime(listing["first_seen_at"], utc=True, format="ISO8601")
    listing = listing[seen < pd.Timestamp(at)]
    listing = listing[listing["snapshot_date"] == listing["snapshot_date"].max()]
    listing = (listing.loc[seen[listing.index].sort_values(kind="stable").index]
                      .drop_duplicates(["team", "player"], keep="last"))
    return combine_reports(off, listing, names, game_date)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Official WNBA injury report (PDF).")
    parser.add_argument("--backfill", nargs=2, type=date.fromisoformat,
                        metavar=("START", "END"))
    args = parser.parse_args()

    if args.backfill:
        backfill(*args.backfill)
        return

    hit = latest_report()
    if hit is None:
        logger.warning("no report published in the last 6 hours")
        return
    slot, body = hit
    df = parse_pdf(body, slot)
    added = archive(df)
    logger.info("report %s: %d rows, %d new archived", slot, len(df), added)
    for (gd, mu), sub in df.groupby(["game_date", "matchup"], sort=False):
        print(f"\n{gd}  {mu}")
        for r in sub.itertuples(index=False):
            who = r.player or "-"
            print(f"  {r.team_name:24} {who:24} {r.status:18} {r.reason or ''}")


if __name__ == "__main__":
    main()
