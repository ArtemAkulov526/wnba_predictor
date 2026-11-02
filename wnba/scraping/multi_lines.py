"""Books with several lines per player and stat (GGBet-style pages).

The collector (ggbet_collect.js) gives one compact line per player-stat, with the name as the
site shows it:

    Name|STAT|line:over/under,line:over/under,...      STAT = P, R, A, T or PRA

Only each player-stat's main line is logged: the line whose over and under odds are closest
(a tie goes to the first listed). A main line with both sides outside 1.60-2.40 is not a real
main line, so it is flagged. A picked alternate line goes in with `props_log add`. --all-lines
keeps every line, so `--closing` can match whichever line was logged.

Usage:
    python -m wnba.scraping.multi_lines data/ggbet_2026-10-26_ATL@GSV_all.txt \\
        --home GSV --away ATL --date 2026-10-26 --log --auto-injuries --bookmaker ggbet
    python -m wnba.scraping.multi_lines data/x_closing_all.txt --home .. --away .. --date .. --closing
"""
from __future__ import annotations

import argparse
import difflib
import logging
import re
from datetime import date
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd

from wnba.csvio import write_csv

from wnba.scraping.saved_lines import ALIASES, translit

logger = logging.getLogger(__name__)

STATS = {"P": "pts", "R": "reb", "A": "ast", "T": "fg3m", "PRA": "pra"}
LOPSIDED = (1.60, 2.40)       # a real main line has at least one side inside this range
MIN_MATCH = 0.6
MIN_FIRST_NAME = 0.5      # below this, it's another player with the same surname
BLOCK_HEADER = re.compile(r"^Гравець\s+(?P<name>.+?)\s+-\s+загальна кількість\s+(?P<market>.+)$")


# --------------------------------------------------------------------------
# names
# --------------------------------------------------------------------------
def _sound(text: str) -> str:
    """Spelling-independent form: Ukrainian and English spellings of a name come closer."""
    t = translit(text).lower().replace("c", "k").replace("g", "h").replace("z", "s").replace("w", "v")
    t = t.replace("ay", "ei").replace("ey", "ei").replace("y", "i")
    return re.sub(r"(.)\1+", r"\1", t)


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def match_name(name: str, roster: Sequence[str]) -> Tuple[Optional[str], float]:
    """(roster name, score 0-1). Word order does not matter ("Канада Джордан" = Jordin Canada).
    A bare surname counts only when it is unique within the roster. A first name far from the
    player's lowers the score below MIN_MATCH, however good the surname, though a similar one can
    still pass: write_lines' league check is what catches those. Below MIN_MATCH: no match."""
    for form in (name, " ".join(reversed(name.split()))):
        if form in ALIASES and ALIASES[form] in roster:
            return ALIASES[form], 1.0
    words = [_sound(w) for w in re.split(r"[\s-]+", name.strip()) if w]
    if not words or not roster:
        return None, 0.0
    if len(words) == 1:
        scored = sorted(((_similar(words[0], _sound(p.split()[-1])), p) for p in roster), reverse=True)
        best, player = scored[0]
        if best >= 0.9 and (len(scored) == 1 or scored[1][0] < 0.9):
            return player, 1.0
        return player, min(best, MIN_MATCH - 0.01)
    results = []
    for player in roster:
        parts = [_sound(w) for w in player.split()]
        first, last = parts[0], parts[-1]
        surname = max(_similar(w, last) for w in words)
        rest = [w for w in words if _similar(w, last) < surname] or words
        # A site may show more of a first name than the box score does: Назара = Naz.
        given = max(1.0 if w.startswith(first) or first.startswith(w) else _similar(w, first) for w in rest)
        score = 0.7 * surname + 0.3 * given
        results.append((score if given >= MIN_FIRST_NAME else min(score, MIN_MATCH - 0.01), player))
    score, player = max(results)
    return player, round(score, 3)


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------
def market_code(title: str) -> Optional[str]:
    """The stat code of a market title. PRA is checked first; other combos are not modelled."""
    t = title.strip().lower()
    if "очок" in t and "передач" in t and "підбирань" in t:
        return "PRA"
    if " та " in t:
        return None
    if "з-за дуги" in t:
        return "T"
    if "підбирань" in t:
        return "R"
    if "асистів" in t or "передач" in t:
        return "A"
    if "очок" in t:
        return "P"
    return None


def parse_compact(text: str) -> pd.DataFrame:
    """Compact lines -> one row per line offered. A broken line raises and names itself."""
    rows: List[dict] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        parts = raw.split("|")
        if len(parts) != 3:
            raise ValueError(f"not Name|STAT|lines: {raw!r}")
        name, code, lines = parts
        if code not in STATS:
            raise ValueError(f"unknown market {code!r} in {raw!r}")
        for item in lines.split(","):
            m = re.fullmatch(r"([\d.]+):([\d.]+)/([\d.]+)", item.strip())
            if not m:
                raise ValueError(f"not line:over/under, {item!r} in {raw!r}")
            rows.append({"name": name, "stat": STATS[code], "line": float(m[1]),
                         "over_odds": float(m[2]), "under_odds": float(m[3])})
    return pd.DataFrame(rows, columns=["name", "stat", "line", "over_odds", "under_odds"])


def page_to_compact(page: str) -> str:
    """A player tab's text -> compact lines, pairing overs and unders by line value. Stops at
    the bet slip. ggbet_collect.js does the same in the browser; this is its checked twin."""
    page = page.split("КУПОН")[0]
    out, name, code = [], None, None
    overs: dict = {}
    unders: dict = {}

    def flush():
        if name and code:
            pairs = [f"{line}:{overs[line]}/{unders[line]}" for line in sorted(overs, key=float) if line in unders]
            if pairs:
                out.append(f"{name}|{code}|{','.join(pairs)}")

    lines = [l.strip() for l in page.splitlines() if l.strip()]
    i = 0
    while i < len(lines):
        header = BLOCK_HEADER.match(lines[i])
        price = re.fullmatch(r"(Більше|Менше)\s+([\d.]+)", lines[i])
        if header:
            flush()
            name, code, overs, unders = header["name"], market_code(header["market"]), {}, {}
        elif price and i + 1 < len(lines):
            (overs if price[1] == "Більше" else unders)[price[2]] = lines[i + 1]
            i += 1
        i += 1
    flush()
    return "\n".join(out)


def main_lines(rows: pd.DataFrame) -> pd.DataFrame:
    """Per player-stat, the line with the closest odds; ties go to the first listed."""
    gap = (rows["over_odds"] - rows["under_odds"]).abs()
    picked = rows.assign(_gap=gap).sort_values("_gap", kind="stable").groupby(["name", "stat"], sort=False).head(1)
    picked = picked.drop(columns="_gap").sort_index()
    lo, hi = LOPSIDED
    outside = lambda s: (s < lo) | (s > hi)
    return picked.assign(lopsided=outside(picked["over_odds"]) & outside(picked["under_odds"]))


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------
def _in_another_game(name: str, score: float, roster: Sequence[str], league: Optional[Sequence[str]]) -> Optional[str]:
    """The league's better match for `name`, if it isn't on this game's roster. No limit on the
    score can do this: right names go as low as 0.58 and wrong ones as high as 0.918, and a logged
    row can't be rewritten later. A bare surname that passed the roster scores 1.0, so nothing
    beats it: this can't check one, since it has no first name to judge across the league."""
    if not league:
        return None
    best, best_score = match_name(name, list(league))
    return best if best not in roster and best_score > score else None


def write_lines(source: Path, home: str, away: str, game_date: str, dest: Path, roster: Sequence[str],
                all_lines: bool = False, league: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """The lines as a CSV for `props_log add-file` or `closing_file`. Names that match no one,
    or whose best match in `league` isn't in this game, are left out and reported, and a lopsided
    main line gets a warning."""
    rows = parse_compact(Path(source).read_text(encoding="utf-8"))
    chosen = rows.assign(lopsided=False) if all_lines else main_lines(rows)
    matches = {n: match_name(n, list(roster)) for n in chosen["name"].unique()}
    for name, (player, score) in matches.items():
        if score < MIN_MATCH:
            logger.warning("%r matched %s at %.2f; left out, check it", name, player, score)
            continue
        elsewhere = _in_another_game(name, score, roster, league)
        if elsewhere:
            logger.warning("%r is closest to %s, who is not in this game's rosters (%s matched only %.2f); "
                           "left out, check it: not in this game", name, elsewhere, player, score)
            matches[name] = (player, 0.0)
    chosen = chosen[chosen["name"].map(lambda n: matches[n][1] >= MIN_MATCH)]
    for r in chosen[chosen["lopsided"]].itertuples():
        logger.warning("%s %s main line %s is lopsided (%.2f/%.2f): not a real main line",
                       r.name, r.stat, r.line, r.over_odds, r.under_odds)
    out = pd.DataFrame({"home": home, "away": away, "date": game_date,
                        "player": chosen["name"].map(lambda n: matches[n][0]), "stat": chosen["stat"],
                        "line": chosen["line"], "over_odds": chosen["over_odds"], "under_odds": chosen["under_odds"]})
    write_csv(out, dest)
    return out


def _roster(home: str, away: str) -> List[str]:
    """Each team's names from its own latest season, so on opening days a team that hasn't played
    yet keeps last season's roster when other teams already have this season's box scores."""
    from wnba.db import SessionLocal
    db = SessionLocal()
    try:
        rows = pd.read_sql("""SELECT DISTINCT p.season, t.abbreviation AS team, p.athlete_name
                               FROM player_game_logs p JOIN teams t ON t.id = p.team_id
                               WHERE t.abbreviation IN (%(h)s, %(a)s)""",
                           db.bind, params={"h": home, "a": away})
    finally:
        db.close()
    return rows.loc[rows["season"] == rows.groupby("team")["season"].transform("max"), "athlete_name"].dropna().drop_duplicates().tolist()


def _league() -> List[str]:
    """Everyone in the last two seasons, so a player who hasn't appeared yet this season still counts."""
    from wnba.db import SessionLocal
    db = SessionLocal()
    try:
        rows = pd.read_sql("SELECT DISTINCT season, athlete_name FROM player_game_logs", db.bind)
    finally:
        db.close()
    return rows.loc[rows["season"] >= rows["season"].max() - 1, "athlete_name"].dropna().drop_duplicates().tolist()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Lines from a book with several lines per player.")
    ap.add_argument("source", type=Path)
    ap.add_argument("--home", required=True)
    ap.add_argument("--away", required=True)
    ap.add_argument("--date", type=date.fromisoformat, required=True, help="US game date")
    ap.add_argument("--out", type=Path, help="default: props_<date>_<AWAY>@<HOME>[_closing].csv beside the source")
    ap.add_argument("--all-lines", action="store_true", help="keep every line, not just the main one")
    ap.add_argument("--log", action="store_true", help="add the props to the log")
    ap.add_argument("--closing", action="store_true", help="store as closing odds (implies --all-lines)")
    ap.add_argument("--auto-injuries", action="store_true")
    ap.add_argument("--bookmaker", help="stored with --log, e.g. ggbet")
    args = ap.parse_args()

    home, away = args.home.upper(), args.away.upper()
    suffix = "_closing" if args.closing else ""
    dest = args.out or args.source.with_name(f"props_{args.date}_{away}@{home}{suffix}.csv")
    out = write_lines(args.source, home, away, args.date.isoformat(), dest, _roster(home, away),
                      all_lines=args.all_lines or args.closing, league=_league())
    logger.info("%d lines written to %s", len(out), dest)
    if args.closing:
        from wnba.ml import props_log
        done, skipped = props_log.closing_file(dest)
        logger.info("closing odds stored for %d logged props; %d not in the log", done, skipped)
    elif args.log:
        from wnba.doctor import warn_if_stale
        from wnba.ml import props_log
        warn_if_stale()
        props_log.add_file(dest, auto_injuries=args.auto_injuries, bookmaker=args.bookmaker)
        props_log.rank_pending()


if __name__ == "__main__":
    main()
