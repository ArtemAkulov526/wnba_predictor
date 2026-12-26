"""Prediction log: record the model's pick and yours BEFORE tip-off, grade after.

Five games cannot tell a good predictor from a lucky one. This keeps a running
record so that, after a few dozen games, you can see whether you or the model
is better -- and, through reason tags, which KINDS of your reasoning beat the
model (e.g. `fatigue`, `injury`) and which do not (e.g. `team-i-like`).

Storage is a plain CSV, `data/prediction_log.csv`, not the database. It is the
one dataset here that cannot be re-scraped: a prediction is only meaningful if
it was written down before the game. A file survives database resets, can be
read and edited by hand. It is kept out of git (data/ is gitignored, the
repository is public) -- back it up separately. Teams are stored by
abbreviation so the file does not depend on database ids.

Usage:
    # before the game
    python -m wnba.ml.tracking log --home IND --away WAS --date 2026-09-22 \\
        --pick WAS --confidence 0.55 --tags fatigue,team-i-like \\
        --note "Clark and Boston played the World Cup"
    python -m wnba.ml.tracking log --home IND --away WAS --date 2026-09-22 \\
        --spread-pick "WAS +4.5" --home-spread-odds 1.87 --away-spread-odds 1.95
                                                # a spread bet: side and line
    python -m wnba.ml.tracking log --home IND --away WAS --spread "IND -4.5"
                                                # the line only; the model is graded at it

    python -m wnba.ml.tracking result --home IND --away WAS --date 2026-09-22 \\
        --home-pts 77 --away-pts 93             # enter a final score by hand
    python -m wnba.ml.tracking grade            # or fill results from game_logs
    python -m wnba.ml.tracking grade --espn     # and from ESPN, when game_logs lags
    python -m wnba.ml.tracking report           # model vs you, overall and by tag
    python -m wnba.ml.tracking list             # every logged game

`grade` reads results from `game_logs`, so run the gamelog scraper first:
    python -m wnba.scraping.basketball_reference --from-season 2026
"""
from __future__ import annotations

import argparse
import logging
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from wnba.paths import DATA_DIR
from wnba.dates import current_season, us_today
from wnba.csvio import add_column, write_csv

logger = logging.getLogger(__name__)

LOG_PATH = DATA_DIR / "prediction_log.csv"
EPS = 1e-6
SMALL_SAMPLE = 30   # below this, results are mostly luck

COLUMNS = [
    "game_date", "away", "home", "neutral_site",
    "model_home_prob", "model_feature_set",
    "user_pick", "user_home_prob", "tags", "note", "backfilled",
    # Decimal odds available when the pick was made -- the price you would
    # actually bet at. NOT the closing line: that is the last pre-game line at
    # tip-off, attached afterwards from data/closing_lines.csv.
    "home_odds", "away_odds", "odds_at",
    "closing_home_spread", "closing_home_odds", "closing_away_odds",
    "closing_home_prob",
    "home_pts", "away_pts", "home_won", "result_source",
    "created_at", "graded_at", "bookmaker", "auto_tags",
    # Spreads, appended last so the columns above keep their bytes. The line and its
    # prices are the bookmaker's at pick time, home view (-15 = home gives 15 points);
    # user_spread_pick is the team backed at that line, empty when there is no spread pick.
    "model_home_margin", "home_spread", "home_spread_odds", "away_spread_odds",
    "spread_at", "user_spread_pick",
]
SPREAD_ODDS_DEFAULT = 1.0 + 100 / 110     # -110, when no spread price was logged
LIKED_PATH = DATA_DIR / "teams_i_like.csv"
LIKED_COLUMNS = ["team", "reason", "since", "until"]
# Which bookmaker's odds a row logged before the column existed carries, by date. Earlier
# rows with odds default to VBet; the owner confirms that label before the 2027 season.
BOOKMAKER_BY_DATE = {"2026-10-26": "ggbet", "2026-10-29": "ggbet", "2026-10-31": "beton"}
LAST_UNLABELLED_DATE = "2026-10-31"
# Spread of final margins around the closing line, fitted on 2026 (12.7 pts);
# used when the lines file has too few finished games to fit its own.
DEFAULT_MARGIN_SIGMA = 12.7


# --------------------------------------------------------------------------
# scoring (pure functions, tested without a database)
# --------------------------------------------------------------------------
@dataclass
class Grade:
    n: int                      # games with a pick
    correct: int
    n_prob: int                 # games with a probability
    log_loss: Optional[float]
    brier: Optional[float]

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else float("nan")

    def line(self) -> str:
        acc = f"{self.correct}/{self.n} ({self.accuracy:.0%})" if self.n else "-"
        ll = f"{self.log_loss:.4f}" if self.log_loss is not None else "-"
        br = f"{self.brier:.4f}" if self.brier is not None else "-"
        return f"picks {acc:>12}   log loss {ll:>7}   brier {br:>7}   (prob on {self.n_prob})"


def grade(picks_home: Sequence[Optional[bool]],
          home_probs: Sequence[Optional[float]],
          home_won: Sequence[bool]) -> Grade:
    """Score picks and home-perspective probabilities against outcomes.

    `picks_home[i]` is True if the home team was picked, False for away, None
    for no pick. Probabilities may be None (pick given without confidence);
    those games count toward accuracy but not toward log loss / Brier.
    """
    picked = [(p, w) for p, w in zip(picks_home, home_won) if p is not None]
    correct = sum(p == w for p, w in picked)

    probs = [(p, w) for p, w in zip(home_probs, home_won) if p is not None]
    if probs:
        log_loss = sum(-math.log(min(max(p if w else 1 - p, EPS), 1.0))
                       for p, w in probs) / len(probs)
        brier = sum((p - (1.0 if w else 0.0)) ** 2 for p, w in probs) / len(probs)
    else:
        log_loss = brier = None
    return Grade(len(picked), correct, len(probs), log_loss, brier)


def normalize_tags(raw: Optional[str]) -> Optional[str]:
    """'Fatigue, team I like' -> 'fatigue,team-i-like'."""
    if not raw:
        return None
    tags = [t.strip().lower().replace(" ", "-") for t in raw.split(",")]
    tags = sorted({t for t in tags if t})
    return ",".join(tags) or None


def user_home_probability(pick_is_home: bool, confidence: Optional[float]) -> Optional[float]:
    """Convert 'I pick X with confidence c' into P(home wins)."""
    if confidence is None:
        return None
    if not 0.5 <= confidence <= 0.99:
        raise ValueError("confidence is your probability that YOUR pick wins: "
                         "use 0.50-0.99")
    return confidence if pick_is_home else 1.0 - confidence


def market_probability(home_odds: float, away_odds: float) -> float:
    """Decimal odds -> P(home wins) with the bookmaker's margin removed.

    1/odds overstates both sides (1/1.75 + 1/2.00 = 1.071, a 7.1% margin);
    normalising the two implied probabilities to sum to 1 removes it.
    """
    if home_odds <= 1.0 or away_odds <= 1.0:
        raise ValueError("decimal odds must be greater than 1.0")
    h, a = 1.0 / home_odds, 1.0 / away_odds
    return h / (h + a)


def bookmaker_margin(home_odds: float, away_odds: float) -> float:
    return 1.0 / home_odds + 1.0 / away_odds - 1.0


def expected_value(prob: float, odds: float) -> float:
    """Expected profit per unit staked at decimal `odds` if `prob` is right."""
    return prob * odds - 1.0


def price_check(your_prob: Optional[float], odds: float, other_odds: Optional[float],
                model_prob: Optional[float] = None) -> str:
    """One line on the price of the side taken: break-even, the market's no-vig %, the model's
    %, and EV by each number, with a warning when your own number says the bet loses.
    `other_odds` is None for a one-sided ladder. Output only; nothing is ever refused."""
    parts = [f"break-even {1.0 / odds:.1%}"]
    parts.append("no other side, so no no-vig market" if other_odds is None
                 else f"market {market_probability(odds, other_odds):.1%}")
    if model_prob is not None:
        parts.append(f"model {model_prob:.1%}")
    if your_prob is not None:
        parts.append(f"your EV {expected_value(your_prob, odds):+.1%}")
    if model_prob is not None:
        parts.append(f"model EV {expected_value(model_prob, odds):+.1%}")
    text = "price: " + ", ".join(parts)
    if your_prob is not None and expected_value(your_prob, odds) < 0:
        text += f"\nWARNING: by your own {your_prob:.0%} this bet has negative expected value."
    return text


def spread_to_probability(home_spread: float, sigma: float = DEFAULT_MARGIN_SIGMA) -> float:
    """Closing point spread -> P(home wins): final margin ~ Normal(-spread, sigma)."""
    return 0.5 * (1.0 + math.erf((-home_spread / sigma) / math.sqrt(2.0)))


def margin_from_probability(home_prob: float, sigma: float = DEFAULT_MARGIN_SIGMA) -> float:
    """P(home wins) -> expected home margin, the inverse of spread_to_probability."""
    p = min(max(float(home_prob), 1e-4), 1 - 1e-4)
    return sigma * NormalDist().inv_cdf(p)


_SPREAD_RE = re.compile(r"^\s*([A-Za-z]{2,4})(?:\s+([+-]?\d+(?:\.\d+)?))?\s*$")


def parse_spread(text: str, home: str, away: str) -> tuple[str, Optional[float]]:
    """'GSV -15' -> ('GSV', home spread). The line is the named team's; the home spread
    is returned (away +15 is home -15). 'GSV' alone gives ('GSV', None)."""
    m = _SPREAD_RE.match(text or "")
    if not m:
        raise ValueError(f"spread {text!r}: write a team and its line, e.g. 'GSV -15'")
    team = m.group(1).upper()
    if team not in (home, away):
        raise ValueError(f"spread {text!r}: the team must be {home} or {away}")
    if m.group(2) is None:
        return team, None
    line = float(m.group(2))
    return team, (line if team == home else -line) + 0.0      # + 0.0 turns -0.0 into 0.0


def _is_whole(x: float) -> bool:
    return abs(x - round(x)) < 1e-9


def cover_probability(home_margin: float, home_spread: float, back_home: bool,
                      sigma: float = DEFAULT_MARGIN_SIGMA) -> tuple[float, float, float]:
    """(win, push, loss) for the side backed, with the final margin ~ Normal(home_margin, sigma).
    The home side wins when margin + spread > 0; a whole-number line pushes on the exact margin,
    except 0: games can't end tied."""
    phi = NormalDist(home_margin, sigma).cdf
    t = -home_spread                      # the margin the home side has to beat
    if _is_whole(t) and abs(t) > 1e-9:
        lo, hi = phi(t - 0.5), phi(t + 0.5)
        win, push, loss = 1.0 - hi, hi - lo, lo
    else:
        win, push, loss = 1.0 - phi(t), 0.0, phi(t)
    return (win, push, loss) if back_home else (loss, push, win)


def model_spread_side(home_margin: float, home_spread: float) -> Optional[bool]:
    """True: the model takes the home side of the line; False: away; None: exactly on it."""
    edge = home_margin + home_spread
    if abs(edge) < 1e-9:
        return None
    return edge > 0


def spread_outcome(home_pts: int, away_pts: int, home_spread: float, back_home: bool) -> str:
    """'win', 'push' or 'loss' for the side backed."""
    c = (home_pts - away_pts) + home_spread
    c = c if back_home else -c
    return "win" if c > 1e-9 else "loss" if c < -1e-9 else "push"


def spread_clv_points(taken_home_spread: float, closing_home_spread: float, back_home: bool) -> float:
    """Points of closing line value: positive when the line closed against the side backed
    (home taken at -5 that closes -7 is +2)."""
    d = taken_home_spread - closing_home_spread
    return d if back_home else -d


def _side_line(home: str, away: str, home_spread: float, back_home: bool) -> str:
    team, line = (home, home_spread) if back_home else (away, -home_spread)
    return f"{team} {line + 0.0:+g}"


def spread_price_check(home_margin: float, home_spread: float, home: str, away: str,
                       back_home: bool, odds: Optional[float] = None,
                       sigma: float = DEFAULT_MARGIN_SIGMA) -> str:
    """One line on a spread bet: the model's margin and side, its P(cover) and EV for the side
    backed. Without a price, -110 is assumed. Output only; nothing is refused."""
    leader = home if home_margin >= 0 else away
    win, push, loss = cover_probability(home_margin, home_spread, back_home, sigma)
    price = odds if odds is not None else SPREAD_ODDS_DEFAULT
    ev = win * (price - 1.0) - loss
    side = model_spread_side(home_margin, home_spread)
    model_side = "on the line" if side is None else _side_line(home, away, home_spread, side)
    text = (f"spread: {_side_line(home, away, home_spread, back_home)}"
            f" | model margin {leader} {abs(home_margin):+.1f}, model side {model_side}"
            f" | model cover {win:.1%}" + (f", push {push:.1%}" if push > 0 else "")
            + f" | model EV {ev:+.1%} at {price:.2f}" + ("" if odds is not None else " (-110 assumed)"))
    return text


# --------------------------------------------------------------------------
# file storage
# --------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _to_bool(value) -> Optional[bool]:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("", "nan", "none", "<na>"):
            return None
        return v in ("true", "1", "yes")
    return bool(value)


def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Give every column a predictable type after a CSV round trip."""
    df = df.copy()
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[COLUMNS].copy()
    if len(df):
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    for col in ("neutral_site", "backfilled"):
        df[col] = [bool(_to_bool(v)) for v in df[col]]
    df["home_won"] = pd.array([_to_bool(v) for v in df["home_won"]], dtype="boolean")
    for col in ("model_home_prob", "user_home_prob", "home_odds", "away_odds",
                "closing_home_spread", "closing_home_odds", "closing_away_odds",
                "closing_home_prob", "model_home_margin", "home_spread",
                "home_spread_odds", "away_spread_odds"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("home_pts", "away_pts"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in ("away", "home", "user_pick", "model_feature_set", "tags", "note",
                "odds_at", "result_source", "created_at", "graded_at", "bookmaker", "auto_tags",
                "spread_at", "user_spread_pick"):
        # Explicit object dtype: pandas 3 infers a string dtype from a plain
        # list and turns every None back into NaN, which then prints as "nan".
        df[col] = pd.Series(
            [None if (v is None or (isinstance(v, float) and math.isnan(v)))
             else str(v) for v in df[col]],
            index=df.index, dtype="object")
    return df


def read_log(path: Path = LOG_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        return _coerce(pd.DataFrame(columns=COLUMNS))
    return _coerce(pd.read_csv(path, dtype=str, keep_default_na=False,
                               na_values=[""]))


def write_log(df: pd.DataFrame, path: Path = LOG_PATH) -> None:
    """Atomic write: a crash mid-save cannot leave a half-written log."""
    write_csv(_coerce(df).sort_values(["game_date", "home"], kind="stable"), path)


def _find(df: pd.DataFrame, game_date: date, home: str, away: str) -> Optional[int]:
    hit = df.index[(df["game_date"] == game_date.isoformat())
                   & (df["home"] == home) & (df["away"] == away)]
    return int(hit[0]) if len(hit) else None


# --------------------------------------------------------------------------
# operations
# --------------------------------------------------------------------------
def _team_ids(db: Session) -> Dict[str, int]:
    from wnba.models import Team
    return dict(db.execute(select(Team.abbreviation, Team.id)).all())


def log_prediction(
    db: Session,
    home: str,
    away: str,
    game_date: date,
    *,
    neutral: bool = False,
    pick: Optional[str] = None,
    confidence: Optional[float] = None,
    tags: Optional[str] = None,
    note: Optional[str] = None,
    model_home_prob: Optional[float] = None,
    model_feature_set: Optional[str] = None,
    backfilled: Optional[bool] = None,
    home_out_players: Optional[List[str]] = None,
    away_out_players: Optional[List[str]] = None,
    injury_report: Optional[pd.DataFrame] = None,
    home_odds: Optional[float] = None,
    away_odds: Optional[float] = None,
    bookmaker: Optional[str] = None,
    spread: Optional[str] = None,
    spread_pick: Optional[str] = None,
    home_spread_odds: Optional[float] = None,
    away_spread_odds: Optional[float] = None,
    path: Path = LOG_PATH,
) -> dict:
    """Record a prediction. Re-logging an UNGRADED game updates it in place.

    Re-logging without new injury info keeps the stored model probability, so
    adding your own pick later cannot silently overwrite an injury-adjusted
    number with a full-strength one. The note is also kept unless a new one
    is given.

    Spreads: `spread` is the bookmaker's line ('GSV -15'); `spread_pick` is your bet,
    a side with its line ('GSV -15') or a side alone when the line is given. Both are
    optional; the model is graded at any logged line. A new line replaces the old
    line's prices; re-logging without one keeps the stored line, prices and pick.
    A new line on a row with a spread pick needs the pick restated, so a bet is never
    graded at a line it wasn't placed at.
    """
    ids = _team_ids(db)
    for code in (home, away) + ((pick,) if pick else ()):
        if code not in ids:
            raise ValueError(f"unknown team code {code!r}")
    if home == away:
        raise ValueError("a team cannot play itself")
    if pick and pick not in (home, away):
        raise ValueError(f"--pick must be {home} or {away}")
    if confidence is not None and not pick:
        raise ValueError("--confidence needs --pick")
    if (home_odds is None) != (away_odds is None):
        raise ValueError("give both --home-odds and --away-odds")
    if home_odds is not None:
        market_probability(home_odds, away_odds)          # validates > 1.0

    line = None
    if spread:
        _, line = parse_spread(spread, home, away)
        if line is None:
            raise ValueError("--spread needs a line, e.g. 'GSV -15'")
    spread_side = None
    if spread_pick:
        spread_side, pick_line = parse_spread(spread_pick, home, away)
        if pick_line is not None:
            if line is not None and abs(pick_line - line) > 1e-9:
                raise ValueError(f"--spread {spread!r} and --spread-pick {spread_pick!r} give different lines")
            line = pick_line
    if (home_spread_odds is None) != (away_spread_odds is None):
        raise ValueError("give both --home-spread-odds and --away-spread-odds")
    if home_spread_odds is not None:
        if line is None:
            raise ValueError("spread odds need the line they are for (--spread or --spread-pick 'TEAM LINE')")
        market_probability(home_spread_odds, away_spread_odds)   # validates > 1.0

    df = read_log(path)
    i = _find(df, game_date, home, away)
    existing = df.loc[i].to_dict() if i is not None else None
    if existing is not None and not pd.isna(existing["home_won"]):
        raise ValueError("that game is already graded; its prediction is locked")
    old = existing or {}
    old_line = old.get("home_spread", float("nan"))
    if spread_side and line is None and pd.isna(old_line):
        raise ValueError(f"--spread-pick {spread_pick!r} has no line: write 'TEAM LINE', e.g. 'GSV -15'")
    old_pick = old.get("user_spread_pick")
    if (old_pick and not spread_side and line is not None and not pd.isna(old_line)
            and abs(line - old_line) > 1e-9):
        raise ValueError(f"your spread bet was {_side_line(home, away, old_line, old_pick == home)}; "
                         "a new line would move it. Restate it with --spread-pick 'TEAM LINE'")

    injuries_given = bool(home_out_players or away_out_players) or injury_report is not None
    if model_home_prob is None and injury_report is not None:
        from wnba.ml.predict import build_predictor, injury_scenarios
        from wnba.scraping.official_injuries import measure_play_rates
        predictor = build_predictor(db, game_date)
        s = injury_scenarios(db, predictor, home, away, injury_report, neutral,
                             rates=measure_play_rates(db), game_date=game_date)
        model_home_prob, model_feature_set = s["headline"], predictor.feature_set
        parts = []
        for side in ("home", "away"):
            d = s["sides"][side]
            by_status: Dict[str, List[str]] = {}
            for x in d["players"]:
                by_status.setdefault(x["status"].lower(), []).append(x["player"])
            bits = [f"{k} " + ", ".join(v) for k, v in by_status.items()]
            sources = sorted({x["source"] for x in d["players"] if x["source"]})
            src = f" [{'/'.join(sources)}]" if sources else ""
            parts.append(f"{d['team']}{src}: " + ("; ".join(bits) or "full strength"))
        auto = "injuries -> " + " | ".join(parts)
        note = auto if note is None else f"{note} | {auto}"
    if model_home_prob is None and existing is not None and not injuries_given:
        model_home_prob = existing["model_home_prob"]        # keep what was logged
        model_feature_set = existing["model_feature_set"]
    if model_home_prob is None:
        from wnba.ml.predict import build_predictor, missing_share
        predictor = build_predictor(db, game_date)
        quality = predictor.uses_quality
        home_out = missing_share(db, home, home_out_players, game_date=game_date, quality=quality)[0] if home_out_players else 0.0
        away_out = missing_share(db, away, away_out_players, game_date=game_date, quality=quality)[0] if away_out_players else 0.0
        model_home_prob = predictor.predict(
            home, away, neutral=neutral,
            home_out=home_out, away_out=away_out).home_win_probability
        model_feature_set = predictor.feature_set

    if backfilled is None:
        # Logged after game day is not a clean pre-game prediction. Game dates
        # are US dates, so compare with the US date, not the local one: a
        # Europe-based user is already on the next day before tip-off.
        backfilled = game_date < us_today()

    row = {
        "game_date": game_date.isoformat(), "away": away, "home": home,
        "neutral_site": neutral,
        "model_home_prob": round(float(model_home_prob), 4),
        "model_feature_set": model_feature_set,
        # Keep an existing pick/tags when re-logging only to refresh the model
        # number (e.g. with --auto-injuries); otherwise the pick was wiped.
        "user_pick": pick if pick else (existing or {}).get("user_pick"),
        "user_home_prob": (user_home_probability(pick == home, confidence) if pick
                           else (existing or {}).get("user_home_prob")),
        "tags": normalize_tags(tags) if tags else (existing or {}).get("tags"),
        "home_odds": home_odds if home_odds is not None else (existing or {}).get("home_odds"),
        "away_odds": away_odds if away_odds is not None else (existing or {}).get("away_odds"),
        "odds_at": _now() if home_odds is not None else (existing or {}).get("odds_at"),
        "closing_home_spread": (existing or {}).get("closing_home_spread"),
        "closing_home_prob": (existing or {}).get("closing_home_prob"),
        "note": note if note is not None else (existing or {}).get("note"),
        "backfilled": backfilled,
        "home_pts": None, "away_pts": None, "home_won": None,
        "result_source": None,
        "created_at": existing["created_at"] if existing else _now(),
        "graded_at": None,
        "bookmaker": bookmaker if bookmaker else (existing or {}).get("bookmaker"),
        "model_home_margin": round(margin_from_probability(model_home_prob), 2),
        "home_spread": line if line is not None else old.get("home_spread"),
        "home_spread_odds": home_spread_odds if line is not None else old.get("home_spread_odds"),
        "away_spread_odds": away_spread_odds if line is not None else old.get("away_spread_odds"),
        "spread_at": _now() if line is not None else old.get("spread_at"),
        "user_spread_pick": spread_side if spread_side else old.get("user_spread_pick"),
    }
    if i is None:
        df = pd.concat([df, _coerce(pd.DataFrame([row]))], ignore_index=True)
    else:
        for k, v in row.items():
            df.at[i, k] = v
    write_log(df, path)
    return row


# --------------------------------------------------------------------------
# liked teams and automatic tags
# --------------------------------------------------------------------------
def load_liked(path: Path = LIKED_PATH) -> pd.DataFrame:
    """The owner's list of teams they like, with dates. No file is the same as an empty list."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=LIKED_COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in LIKED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    for column in ("since", "until"):
        for value in df[column]:
            if value:
                date.fromisoformat(value)               # a bad date raises here
    return df[LIKED_COLUMNS].assign(until=df["until"].replace("", None))


def _liked_on(liked: Optional[pd.DataFrame], team: str, day: str) -> Optional[str]:
    """The reason `team` counts as liked on `day`, or None. Never before its `since`."""
    if liked is None or liked.empty:
        return None
    rows = liked[(liked["team"] == team) & (liked["since"] <= day)
                 & (liked["until"].isna() | (liked["until"].fillna("9999") >= day))]
    return rows.iloc[0]["reason"] if len(rows) else None


def classify_liked(done: pd.DataFrame, liked: pd.DataFrame) -> pd.DataFrame:
    """Adds liked_class (for / against / both liked / no liked team) and liked_reason."""
    classes, reasons = [], []
    for r in done.itertuples(index=False):
        home, away = _liked_on(liked, r.home, r.game_date), _liked_on(liked, r.away, r.game_date)
        if home and away:
            classes.append("both liked")
            reasons.append(home)
        elif not home and not away:
            classes.append("no liked team")
            reasons.append(None)
        else:
            team, reason = (r.home, home) if home else (r.away, away)
            classes.append("for" if r.user_pick == team else "against")
            reasons.append(reason)
    return done.assign(liked_class=classes, liked_reason=reasons)


def _liked_line(label: str, rows: pd.DataFrame) -> str:
    you, model = _grade_frame(rows, "user"), _grade_frame(rows, "model")
    b = betting_summary(rows, "user")
    money = (f"   {b['units_every']:+.2f} units, +EV only {b['units_value']:+.2f} on {b['n_value']}" if b else "")
    return f"  {label:14} n={len(rows):3d}   you {you.correct}/{you.n}   model {model.correct}/{model.n}{money}"


def print_liked(done: pd.DataFrame, liked: pd.DataFrame) -> None:
    if liked.empty:
        print("\nYOUR LIKED TEAMS: none listed (data/teams_i_like.csv)")
        return
    picks = classify_liked(done[done["user_pick"].notna()], liked)
    print("\nYOUR LIKED TEAMS (only games within each row's dates)")
    for key, label in (("for", "picked for"), ("against", "picked against"), ("both liked", "both liked"),
                       ("no liked team", "no liked team")):
        rows = picks[picks["liked_class"] == key]
        if not rows.empty:
            print(_liked_line(label, rows))
    for reason, rows in picks[picks["liked_reason"].notna()].groupby("liked_reason"):
        print(_liked_line(str(reason)[:14], rows))


WINS_NEEDED = {"first_round": 2, "semifinals": 3, "finals": 4}
ROUNDS = ["first_round", "semifinals", "finals"]


def _is_elimination(day: str, home: str, away: str, games: pd.DataFrame) -> bool:
    """From the series state BEFORE the game: is one team a win from taking the series?"""
    season = current_season(date.fromisoformat(day))
    earlier = games[games["is_playoff"].astype(bool) & (games["date"] < day) & (games["season"] == season)]
    meeting = earlier[(earlier["team"] == home) & (earlier["opp"] == away)]
    if meeting.empty:                           # game 1 of a series, or not the playoffs
        return False
    other_series = earlier[(earlier["team"] == home) & (earlier["opp"] != away)]["opp"].nunique()
    needed = WINS_NEEDED[ROUNDS[min(other_series, 2)]]
    return max(int(meeting["won"].astype(bool).sum()), int((~meeting["won"].astype(bool)).sum())) == needed - 1


def auto_tags(row: dict, games: pd.DataFrame, liked: Optional[pd.DataFrame]) -> str:
    """Facts known before tip-off, comma-separated. `games`: team-games with columns date,
    team, opp, won, is_playoff, season; only games before the row's date are used. Empty
    without a pick, because the tags describe the pick."""
    pick = row.get("user_pick")
    if not isinstance(pick, str) or not pick:
        return ""
    day, home, away = row["game_date"], row["home"], row["away"]
    tags = ["home-pick" if pick == home else "away-pick"]
    home_odds, away_odds = row.get("home_odds"), row.get("away_odds")
    if home_odds not in (None, "") and away_odds not in (None, "") and not pd.isna(home_odds) and not pd.isna(away_odds):
        mine, other = (float(home_odds), float(away_odds)) if pick == home else (float(away_odds), float(home_odds))
        tags.append("favourite" if mine < other else "underdog")
    if _is_elimination(day, home, away, games):
        tags.append("elimination")
    yesterday = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
    played = games.loc[games["date"] == yesterday, "team"]
    if pick in set(played):
        tags.append("back-to-back")
    other_team = away if pick == home else home
    if _liked_on(liked, pick, day):
        tags.append("liked-team")
    if _liked_on(liked, other_team, day):
        tags.append("against-liked-team")
    return ",".join(tags)


def team_games_for_tags(db: Session) -> pd.DataFrame:
    return pd.read_sql("""SELECT to_char(g.date,'YYYY-MM-DD') date, t.abbreviation team, o.abbreviation opp,
                                 g.won, g.is_playoff, g.season
                          FROM game_logs g JOIN teams t ON t.id = g.team_id JOIN teams o ON o.id = g.opponent_id""", db.bind)


def backfill_auto_tags(path: Path = LOG_PATH, games: Optional[pd.DataFrame] = None,
                       liked: Optional[pd.DataFrame] = None) -> bool:
    """Write the auto_tags column for every row. Backfilling is not hindsight: these are facts
    known before tip-off. Run it again after changing the liked list. No other column moves."""
    return add_column(path, "auto_tags", lambda r: auto_tags(r, games, liked), replace=True)


def bookmaker_for(game_date: str, has_odds: bool) -> str:
    """The backfill label of a row logged before the bookmaker column existed."""
    if not has_odds or game_date > LAST_UNLABELLED_DATE:
        return ""
    return BOOKMAKER_BY_DATE.get(game_date, "vbet")


def backfill_bookmaker(path: Path = LOG_PATH) -> bool:
    """Add the bookmaker column by date, leaving every other byte of the log alone."""
    return add_column(path, "bookmaker", lambda r: bookmaker_for(r["game_date"], bool(r["home_odds"])))


def record_result(home: str, away: str, game_date: date,
                  home_pts: int, away_pts: int, path: Path = LOG_PATH) -> dict:
    """Grade a logged game by hand, for when basketball-reference lags."""
    if home_pts == away_pts:
        raise ValueError("WNBA games cannot end tied")
    df = read_log(path)
    i = _find(df, game_date, home, away)
    if i is None:
        raise ValueError(f"no logged prediction for {away}@{home} on {game_date}")
    df.at[i, "home_pts"] = int(home_pts)
    df.at[i, "away_pts"] = int(away_pts)
    df.at[i, "home_won"] = home_pts > away_pts
    df.at[i, "result_source"] = "manual"
    df.at[i, "graded_at"] = _now()
    write_log(df, path)
    return {"home": home, "away": away, "home_won": home_pts > away_pts}


def amend_backfilled(home: str, away: str, game_date: date, confidence: float,
                     tags: Optional[str] = None, path: Path = LOG_PATH) -> dict:
    """Add your confidence (and tags) to a BACKFILLED row after grading.

    Graded predictions are otherwise locked. This is the one exception, and
    only for rows already flagged backfilled -- i.e. recorded after tip-off,
    which `report --clean-only` excludes. The pick itself cannot change.
    """
    df = read_log(path)
    i = _find(df, game_date, home, away)
    if i is None:
        raise ValueError(f"no logged prediction for {away}@{home} on {game_date}")
    if not df.at[i, "backfilled"]:
        raise ValueError("only backfilled rows can be amended after grading")
    pick = df.at[i, "user_pick"]
    if pick is None:
        raise ValueError("row has no pick to attach a confidence to")
    df.at[i, "user_home_prob"] = user_home_probability(pick == home, confidence)
    if tags:
        merged = ",".join(filter(None, [df.at[i, "tags"], tags]))
        df.at[i, "tags"] = normalize_tags(merged)
    write_log(df, path)
    return df.loc[i].to_dict()


def record_closing_odds(home: str, away: str, game_date: date,
                        home_odds: float, away_odds: float,
                        path: Path = LOG_PATH) -> dict:
    """Store the closing moneyline (last pre-game odds) for a logged game.

    Preferred over a spread for the closing probability: it is the market's
    own win price, with only the bookmaker's margin to remove.
    """
    df = read_log(path)
    i = _find(df, game_date, home, away)
    if i is None:
        raise ValueError(f"no logged prediction for {away}@{home} on {game_date}")
    df.at[i, "closing_home_odds"] = float(home_odds)
    df.at[i, "closing_away_odds"] = float(away_odds)
    df.at[i, "closing_home_prob"] = round(market_probability(home_odds, away_odds), 4)
    write_log(df, path)
    return df.loc[i].to_dict()


def attach_espn_closing(path: Path = LOG_PATH, odds_path: Optional[Path] = None) -> int:
    """Fill the closing moneyline for logged games that have none, from the
    DraftKings closing prices collected by wnba.scraping.espn_odds.

    Only rows marked `close` (finished games) are used, and a moneyline you
    entered by hand is never overwritten. Returns rows updated.
    """
    odds_path = Path(odds_path or DATA_DIR / "espn_odds.csv")
    if not odds_path.exists():
        return 0
    o = pd.read_csv(odds_path, dtype={"game_date": str})
    o = o[(o["status"] == "close") & o["home_ml"].notna() & o["away_ml"].notna()]
    close = {(r.game_date, r.home, r.away): (float(r.home_ml), float(r.away_ml))
             for r in o.itertuples(index=False)}
    df = read_log(path)
    updated = 0
    for i in df.index:
        key = (str(df.at[i, "game_date"]), df.at[i, "home"], df.at[i, "away"])
        if key not in close or not pd.isna(df.at[i, "closing_home_odds"]):
            continue
        h, a = close[key]
        df.at[i, "closing_home_odds"], df.at[i, "closing_away_odds"] = h, a
        df.at[i, "closing_home_prob"] = round(market_probability(h, a), 4)
        updated += 1
    if updated:
        write_log(df, path)
    return updated


def attach_espn_closing_spreads(path: Path = LOG_PATH, odds_path: Optional[Path] = None) -> int:
    """Fill an EMPTY closing spread from DraftKings' closing line (wnba.scraping.espn_odds),
    for finished games only. A spread already stored (e.g. TeamRankings') is kept, and the
    closing probability is left to the moneyline. Returns rows updated."""
    odds_path = Path(odds_path or DATA_DIR / "espn_odds.csv")
    if not odds_path.exists():
        return 0
    o = pd.read_csv(odds_path, dtype={"game_date": str})
    o = o[(o["status"] == "close") & o["home_spread"].notna()]
    close = {(r.game_date, r.home, r.away): float(r.home_spread) for r in o.itertuples(index=False)}
    df = read_log(path)
    updated = 0
    for i in df.index:
        key = (str(df.at[i, "game_date"]), df.at[i, "home"], df.at[i, "away"])
        if key in close and pd.isna(df.at[i, "closing_home_spread"]):
            df.at[i, "closing_home_spread"] = close[key]
            updated += 1
    if updated:
        write_log(df, path)
    return updated


def attach_closing_lines(path: Path = LOG_PATH,
                         lines_path: Optional[Path] = None) -> int:
    """Fill the closing spread for logged games from data/closing_lines.csv.

    Only FINISHED games are used (a row with a final margin): for those the
    stored line is the true closing line; for an upcoming game it would just
    be the current line. Games listed home/away the other way round are
    matched too, with the spread's sign flipped. Returns rows updated.
    """
    lines_path = Path(lines_path or DATA_DIR / "closing_lines.csv")
    if not lines_path.exists():
        return 0
    lines = pd.read_csv(lines_path).dropna(subset=["home_spread", "home_pts_margin"])
    if lines.empty:
        return 0
    sigma = (float((lines["home_pts_margin"] + lines["home_spread"]).std(ddof=1))
             if len(lines) >= 50 else DEFAULT_MARGIN_SIGMA)
    spreads = {(r.game_date, r.home, r.away): float(r.home_spread)
               for r in lines.itertuples(index=False)}

    df = read_log(path)
    updated = 0
    for i in df.index:
        d, h, a = df.at[i, "game_date"], df.at[i, "home"], df.at[i, "away"]
        if (d, h, a) in spreads:
            s = spreads[(d, h, a)]
        elif (d, a, h) in spreads:
            s = -spreads[(d, a, h)]
        else:
            continue
        df.at[i, "closing_home_spread"] = s
        if pd.isna(df.at[i, "closing_home_odds"]):       # moneyline beats spread
            df.at[i, "closing_home_prob"] = round(spread_to_probability(s, sigma), 4)
        updated += 1
    if updated:
        write_log(df, path)
    return updated


def betting_summary(df: pd.DataFrame, who: str = "user") -> Optional[dict]:
    """Flat 1-unit results at the logged odds, for graded games with odds.

    who="user": back your pick every time, and separately only when your own
    probability says the bet has positive expected value (either side).
    who="model": the same using the model's probability.
    Also closing line value: how the closing probability of the side backed
    compares with the market probability at the time of the pick.
    """
    rows = df[df["home_won"].notna() & df["home_odds"].notna()]
    if who == "user":
        rows = rows[rows["user_pick"].notna()]
    if rows.empty:
        return None

    every = value = 0.0
    n_every = n_value = 0
    clv = []
    for r in rows.itertuples(index=False):
        won_home = bool(r.home_won)
        if who == "user":
            back_home = r.user_pick == r.home
            prob = r.user_home_prob
        else:
            back_home = r.model_home_prob >= 0.5
            prob = r.model_home_prob
        odds = r.home_odds if back_home else r.away_odds
        every += (odds - 1.0) if back_home == won_home else -1.0
        n_every += 1

        if prob is not None and not pd.isna(prob):
            ev_home = expected_value(prob, r.home_odds)
            ev_away = expected_value(1 - prob, r.away_odds)
            if max(ev_home, ev_away) > 0:
                side_home = ev_home >= ev_away
                o = r.home_odds if side_home else r.away_odds
                value += (o - 1.0) if side_home == won_home else -1.0
                n_value += 1

        if not pd.isna(r.closing_home_prob):
            taken = market_probability(r.home_odds, r.away_odds)
            taken = taken if back_home else 1 - taken
            close = r.closing_home_prob if back_home else 1 - r.closing_home_prob
            clv.append(close - taken)

    return {"n_every": n_every, "units_every": round(every, 2),
            "n_value": n_value, "units_value": round(value, 2),
            "n_clv": len(clv), "mean_clv": sum(clv) / len(clv) if clv else None}


def spread_summary(df: pd.DataFrame, who: str = "model") -> Optional[dict]:
    """Against-the-spread record at the logged line, 1 unit per bet at the logged spread
    price (-110 when none), for graded rows with a line. who="model": the side the model's
    margin takes against the line (none when exactly on it); who="user": user_spread_pick.
    Closing line value in points where a closing spread is stored."""
    rows = df[df["home_won"].notna() & df["home_pts"].notna() & df["home_spread"].notna()]
    if who == "user":
        rows = rows[rows["user_spread_pick"].notna()]
    out = {"n": 0, "won": 0, "lost": 0, "push": 0, "units": 0.0, "n_clv": 0, "mean_clv_pts": None}
    clv = []
    for r in rows.itertuples(index=False):
        if who == "user":
            back_home = r.user_spread_pick == r.home
        else:
            margin = (r.model_home_margin if not pd.isna(r.model_home_margin)
                      else margin_from_probability(r.model_home_prob))
            back_home = model_spread_side(margin, r.home_spread)
            if back_home is None:
                continue
        result = spread_outcome(int(r.home_pts), int(r.away_pts), r.home_spread, back_home)
        odds = r.home_spread_odds if back_home else r.away_spread_odds
        odds = SPREAD_ODDS_DEFAULT if pd.isna(odds) else float(odds)
        out["n"] += 1
        if result == "win":
            out["won"] += 1
            out["units"] += odds - 1.0
        elif result == "loss":
            out["lost"] += 1
            out["units"] -= 1.0
        else:
            out["push"] += 1
        if not pd.isna(r.closing_home_spread):
            clv.append(spread_clv_points(r.home_spread, r.closing_home_spread, back_home))
    if out["n"] == 0:
        return None
    out["n_clv"] = len(clv)
    out["mean_clv_pts"] = sum(clv) / len(clv) if clv else None
    return out


def print_spreads(done: pd.DataFrame) -> None:
    lines, any_clv = [], False
    for who, label in (("model", "model"), ("user", "you")):
        s = spread_summary(done, who)
        if s is None:
            continue
        any_clv = any_clv or s["mean_clv_pts"] is not None
        text = (f"  {label:6} {s['n']:3d} bets   {s['won']}-{s['lost']}-{s['push']} (W-L-P)   "
                f"{s['units']:+.2f} units")
        if s["mean_clv_pts"] is not None:
            pct = s["mean_clv_pts"] / (DEFAULT_MARGIN_SIGMA * math.sqrt(2 * math.pi))
            text += (f"   closing line value {s['mean_clv_pts']:+.2f} pts (about {pct:+.1%})"
                     f" on {s['n_clv']}")
        lines.append(text)
    if lines:
        print("\nAGAINST THE SPREAD (1 unit at the logged line and price; -110 when no price)")
        print("\n".join(lines))
        if any_clv:
            print("  closing line value: positive = you got a better number than the closing line")


def _scraped_results(db: Session, since: str) -> pd.DataFrame:
    """Home-side results from game_logs on or after `since`, keyed like the log."""
    return pd.read_sql("""
        SELECT to_char(g.date, 'YYYY-MM-DD') game_date, h.abbreviation home,
               a.abbreviation away, g.pts s_home_pts, g.opp_pts s_away_pts,
               g.won s_home_won
        FROM game_logs g JOIN teams h ON h.id = g.team_id
        JOIN teams a ON a.id = g.opponent_id
        WHERE g.date >= %(since)s""", db.bind, params={"since": since})


def grade_pending(db: Session, path: Path = LOG_PATH) -> tuple[int, int]:
    """Fill in results from game_logs. Returns (graded now, still pending)."""
    df = read_log(path)
    pending = df.index[df["home_won"].isna()]
    if len(pending) == 0:
        return 0, 0
    scraped = _scraped_results(db, df.loc[pending, "game_date"].min())
    scraped = scraped.set_index(["game_date", "home", "away"])
    graded = 0
    for i in pending:
        key = (df.at[i, "game_date"], df.at[i, "home"], df.at[i, "away"])
        if key not in scraped.index:
            continue
        s = scraped.loc[key]
        df.at[i, "home_pts"] = int(s["s_home_pts"])
        df.at[i, "away_pts"] = int(s["s_away_pts"])
        df.at[i, "home_won"] = bool(s["s_home_won"])
        df.at[i, "result_source"] = "scraped"
        df.at[i, "graded_at"] = _now()
        graded += 1
    write_log(df, path)
    return graded, len(pending) - graded


ESPN_API = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba"


def _espn_board(day: str) -> dict:
    import requests
    r = requests.get(f"{ESPN_API}/scoreboard", params={"dates": day.replace("-", "")}, timeout=20)
    r.raise_for_status()
    return r.json()


def final_scores(board: dict) -> Dict[tuple, tuple]:
    """{(home, away): (home points, away points)} for the games ESPN marks as completed."""
    from wnba.scraping.player_logs import ABBR_ALIASES
    out = {}
    for event in board.get("events", []):
        comp = event["competitions"][0]
        if not comp["status"]["type"]["completed"]:
            continue
        side = {c["homeAway"]: c for c in comp["competitors"]}
        code = lambda c: ABBR_ALIASES.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
        out[(code(side["home"]), code(side["away"]))] = (int(side["home"]["score"]), int(side["away"]["score"]))
    return out


def grade_espn(path: Path = LOG_PATH, fetch=_espn_board) -> tuple[int, int]:
    """Grade pending rows from ESPN's final scores, for when game_logs lags. Only games ESPN
    marks as completed; graded rows are never touched. Returns (graded now, still pending).
    The `report` check against game_logs still runs once game_logs catches up."""
    df = read_log(path)
    pending = df.index[df["home_won"].isna()]
    graded = 0
    for day in sorted(set(df.loc[pending, "game_date"])):
        scores = final_scores(fetch(day))
        for i in pending[df.loc[pending, "game_date"] == day]:
            key = (df.at[i, "home"], df.at[i, "away"])
            if key not in scores:
                continue
            home_pts, away_pts = scores[key]
            df.at[i, "home_pts"], df.at[i, "away_pts"] = home_pts, away_pts
            df.at[i, "home_won"] = home_pts > away_pts
            df.at[i, "result_source"] = "espn"
            df.at[i, "graded_at"] = _now()
            graded += 1
    if graded:
        write_log(df, path)
    return graded, len(pending) - graded


def scraped_conflicts(db: Session, df: pd.DataFrame) -> pd.DataFrame:
    """Graded rows whose recorded score disagrees with game_logs."""
    done = df[df["home_won"].notna()]
    if done.empty:
        return done
    m = done.merge(_scraped_results(db, done["game_date"].min()),
                   on=["game_date", "home", "away"])
    bad = m[(m["home_pts"] != m["s_home_pts"]) | (m["away_pts"] != m["s_away_pts"])]
    return bad[["game_date", "away", "home", "away_pts", "home_pts",
                "s_away_pts", "s_home_pts"]]


def load_log(path: Path = LOG_PATH) -> pd.DataFrame:
    df = read_log(path)
    df["model_pick"] = [h if p >= 0.5 else a for h, a, p in
                        zip(df["home"], df["away"], df["model_home_prob"])]
    return df


def _grade_frame(df: pd.DataFrame, who: str) -> Grade:
    won = [bool(w) for w in df["home_won"]]
    if who == "model":
        return grade([p >= 0.5 for p in df["model_home_prob"]],
                     list(df["model_home_prob"]), won)
    picks = [None if u is None else (u == h) for u, h in zip(df["user_pick"], df["home"])]
    probs = [None if pd.isna(p) else float(p) for p in df["user_home_prob"]]
    return grade(picks, probs, won)


CAL_EDGES = [0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 1.00001]
CAL_MIN_BUCKET = 10   # below this a bucket's hit rate is mostly luck


def calibration_rows(probs: Sequence[float], hits: Sequence[bool],
                     edges: Sequence[float] = CAL_EDGES) -> List[dict]:
    """Group picks by stated probability; compare it with how often they won.

    `probs` is the probability given to the side that was picked (>= 0.5) and
    `hits` whether that side won. A well-calibrated "60%" wins about 60%.
    """
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [(p, h) for p, h in zip(probs, hits) if lo <= p < hi]
        if not sel:
            continue
        stated = sum(p for p, _ in sel) / len(sel)
        actual = sum(h for _, h in sel) / len(sel)
        rows.append({"bucket": f"{lo:.0%}-{min(hi, 1):.0%}", "n": len(sel),
                     "stated": stated, "actual": actual, "gap": actual - stated})
    return rows


def _pick_probs(done: pd.DataFrame, who: str) -> tuple[list, list]:
    """(probability given to the picked side, did it win) per graded game."""
    probs, hits = [], []
    for r in done.itertuples():
        won_home = bool(r.home_won)
        if who == "model":
            p = r.model_home_prob
            probs.append(max(p, 1 - p))
            hits.append((p >= 0.5) == won_home)
        elif who == "user":
            if r.user_pick is None or pd.isna(r.user_home_prob):
                continue
            home = r.user_pick == r.home
            probs.append(r.user_home_prob if home else 1 - r.user_home_prob)
            hits.append(home == won_home)
        elif who == "market":
            if pd.isna(r.home_odds):
                continue
            p = market_probability(r.home_odds, r.away_odds)
            probs.append(max(p, 1 - p))
            hits.append((p >= 0.5) == won_home)
    return probs, hits


def print_calibration(done: pd.DataFrame) -> None:
    print("\nCALIBRATION (does a stated 60% win about 60%?)")
    for who, label in (("model", "model"), ("user", "you"), ("market", "market")):
        probs, hits = _pick_probs(done, who)
        if not probs:
            continue
        print(f"  {label}  ({len(probs)} games)")
        for r in calibration_rows(probs, hits):
            flag = "   (too few)" if r["n"] < CAL_MIN_BUCKET else ""
            print(f"    {r['bucket']:>9}  n={r['n']:3d}   said {r['stated']:5.1%}   "
                  f"won {r['actual']:5.1%}   gap {r['gap']:+6.1%}{flag}")
        stated = sum(probs) / len(probs)
        actual = sum(hits) / len(hits)
        print(f"    {'overall':>9}  n={len(probs):3d}   said {stated:5.1%}   won {actual:5.1%}   "
              f"gap {actual - stated:+6.1%}  "
              f"({'under' if actual > stated else 'over'}confident on average)")
    print(f"  buckets under {CAL_MIN_BUCKET} games are noise; read the overall line first.")


def report(db: Optional[Session] = None, clean_only: bool = False,
           path: Path = LOG_PATH, liked_path: Path = LIKED_PATH) -> None:
    df = load_log(path)
    if df.empty:
        print(f"prediction log is empty ({path}) -- start with: "
              "python -m wnba.ml.tracking log ...")
        return

    pending = df[df["home_won"].isna()]
    done = df[df["home_won"].notna()].copy()
    backfilled = int(sum(done["backfilled"]))
    if clean_only:
        done = done[[not b for b in done["backfilled"]]]

    print(f"logged {len(df)}   graded {len(df) - len(pending)}   pending {len(pending)}"
          + (f"   (backfilled graded: {backfilled}"
             f"{', excluded' if clean_only else ', included'})" if backfilled else ""))
    if done.empty:
        print("nothing graded yet -- enter scores with `result`, or scrape and `grade`")
        return

    print("\nOVERALL")
    print(f"  model  {_grade_frame(done, 'model').line()}")
    print(f"  you    {_grade_frame(done, 'user').line()}")
    mk = done[done["home_odds"].notna()]
    if not mk.empty:
        mp = [market_probability(h, a) for h, a in zip(mk["home_odds"], mk["away_odds"])]
        g = grade([x >= 0.5 for x in mp], mp, [bool(w) for w in mk["home_won"]])
        print(f"  market {g.line()}   <- odds at pick time")
    cl = done[done["closing_home_prob"].notna()]
    if not cl.empty:
        cp = list(cl["closing_home_prob"])
        g = grade([x >= 0.5 for x in cp], cp, [bool(w) for w in cl["home_won"]])
        print(f"  close  {g.line()}   <- closing line (moneyline if entered, else spread)")

    for who, label in (("user", "YOU"), ("model", "MODEL")):
        b = betting_summary(done, who)
        if not b:
            continue
        print(chr(10) + f"BETTING, {label} (1 unit per bet at the logged odds)")
        print(f"  back every pick      {b['n_every']:3d} bets   {b['units_every']:+.2f} units")
        print(f"  only positive-EV     {b['n_value']:3d} bets   {b['units_value']:+.2f} units")
        if b["mean_clv"] is not None:
            print(f"  closing line value   {b['mean_clv']:+.1%} avg on {b['n_clv']} bets "
                  "(positive = the market moved your way)")

    print_spreads(done)
    print_calibration(done)

    both = done[done["user_pick"].notna()]
    disagree = both[both["user_pick"] != both["model_pick"]]
    if not disagree.empty:
        you = sum(u == (h if w else a) for u, h, a, w in
                  zip(disagree["user_pick"], disagree["home"],
                      disagree["away"], disagree["home_won"]))
        print(f"\nWHEN YOU DISAGREED WITH THE MODEL ({len(disagree)} games)")
        print(f"  you were right {you}, the model was right {len(disagree) - you}")

    tagged = done[done["tags"].notna()].copy()
    if not tagged.empty:
        tagged["tag"] = tagged["tags"].str.split(",")
        tagged = tagged.explode("tag")
        print("\nBY REASON TAG (your picks vs the model on the same games)")
        for tag, sub in tagged.groupby("tag"):
            y, m = _grade_frame(sub, "user"), _grade_frame(sub, "model")
            print(f"  {tag:18} n={len(sub):3d}   you {y.correct}/{y.n}   "
                  f"model {m.correct}/{m.n}")

    automatic = done[done["auto_tags"].notna() & (done["auto_tags"] != "")].copy()
    if not automatic.empty:
        automatic["tag"] = automatic["auto_tags"].str.split(",")
        automatic = automatic.explode("tag")
        print("\nBY AUTOMATIC TAG (facts known before tip-off; your picks vs the model)")
        for tag, sub_rows in automatic.groupby("tag"):
            y, m = _grade_frame(sub_rows, "user"), _grade_frame(sub_rows, "model")
            print(f"  {tag:18} n={len(sub_rows):3d}   you {y.correct}/{y.n}   model {m.correct}/{m.n}")

    print_liked(done, load_liked(liked_path))

    if db is not None:
        conflicts = scraped_conflicts(db, df)
        if not conflicts.empty:
            logger.warning("logged scores disagree with scraped game_logs:\n%s",
                           conflicts.to_string(index=False))

    if len(done) < SMALL_SAMPLE:
        print(f"\nnote: {len(done)} graded games. Below ~{SMALL_SAMPLE}, "
              "differences are mostly luck -- keep logging.")


def list_log(path: Path = LOG_PATH) -> None:
    df = load_log(path)
    if df.empty:
        print(f"prediction log is empty ({path})")
        return
    for r in df.itertuples(index=False):
        side = max(r.model_home_prob, 1 - r.model_home_prob)
        if pd.isna(r.home_won):
            result = "pending"
        else:
            result = f"{r.away} {r.away_pts}-{r.home_pts} {r.home}"
        you = "-" if r.user_pick is None else r.user_pick
        if not pd.isna(r.user_home_prob):
            p = r.user_home_prob if r.user_pick == r.home else 1 - r.user_home_prob
            you += f" {p:.0%}"
        flag = " [backfilled]" if r.backfilled else ""
        odds = ""
        if not pd.isna(r.home_odds):
            odds = f"odds {r.away_odds:.2f}/{r.home_odds:.2f}"
            if r.user_pick is not None and not pd.isna(r.user_home_prob):
                back_home = r.user_pick == r.home
                p_pick = r.user_home_prob if back_home else 1 - r.user_home_prob
                o = r.home_odds if back_home else r.away_odds
                odds += f" EV(pick) {expected_value(p_pick, o):+.0%}"
        spread = ""
        if not pd.isna(r.home_spread):
            spread = f"spread {_side_line(r.home, r.away, r.home_spread, True)}"
            if r.user_spread_pick is not None:
                spread += f" you {_side_line(r.home, r.away, r.home_spread, r.user_spread_pick == r.home)}"
            spread += "  "
        print(f"{r.game_date}  {r.away}@{r.home}   model {r.model_pick} {side:5.1%}"
              f"   you {you:9}  {result:18}  {odds:30} {spread}{r.tags or ''}{flag}")


def _live_report(db: Session, game_date: date) -> pd.DataFrame:
    """Official report where filed, ESPN otherwise; both are archived."""
    from wnba.scraping.official_injuries import combined_report
    return combined_report(db, game_date)


# --------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Prediction log.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_log = sub.add_parser("log", help="record a prediction before tip-off")
    p_log.add_argument("--home", required=True)
    p_log.add_argument("--away", required=True)
    p_log.add_argument("--date", type=date.fromisoformat, default=us_today())
    p_log.add_argument("--neutral", action="store_true")
    p_log.add_argument("--pick", help="team you think wins")
    p_log.add_argument("--confidence", type=float,
                       help="your probability that YOUR pick wins, 0.50-0.99")
    p_log.add_argument("--tags", help="comma-separated reasons, e.g. fatigue,injury")
    p_log.add_argument("--note")
    p_log.add_argument("--home-out", help='missing home players, e.g. "Satou Sabally"')
    p_log.add_argument("--away-out", help='missing away players, e.g. "Azzi Fudd,Alanna Smith"')
    p_log.add_argument("--home-odds", type=float, help="decimal odds on the home team, e.g. 2.00")
    p_log.add_argument("--away-odds", type=float, help="decimal odds on the away team, e.g. 1.75")
    p_log.add_argument("--bookmaker", help="whose odds these are, e.g. ggbet")
    p_log.add_argument("--spread", help="the bookmaker's spread, a team and its line, e.g. \"GSV -15\"")
    p_log.add_argument("--spread-pick",
                       help="your spread bet: side and line, e.g. \"GSV -15\" (or just GSV with --spread)")
    p_log.add_argument("--home-spread-odds", type=float, help="decimal price on the home side of the spread")
    p_log.add_argument("--away-spread-odds", type=float, help="decimal price on the away side of the spread")
    p_log.add_argument("--auto-injuries", action="store_true",
                       help="use the latest injury report (official PDF, ESPN fallback)")

    p_res = sub.add_parser("result", help="enter a final score by hand")
    p_res.add_argument("--home", required=True)
    p_res.add_argument("--away", required=True)
    p_res.add_argument("--date", type=date.fromisoformat, required=True)
    p_res.add_argument("--home-pts", type=int, required=True)
    p_res.add_argument("--away-pts", type=int, required=True)

    p_cl = sub.add_parser("closing", help="enter the closing moneyline by hand")
    p_cl.add_argument("--home", required=True)
    p_cl.add_argument("--away", required=True)
    p_cl.add_argument("--date", type=date.fromisoformat, required=True)
    p_cl.add_argument("--home-odds", type=float, required=True)
    p_cl.add_argument("--away-odds", type=float, required=True)

    p_am = sub.add_parser("amend", help="add confidence/tags to a backfilled row after grading")
    p_am.add_argument("--home", required=True)
    p_am.add_argument("--away", required=True)
    p_am.add_argument("--date", type=date.fromisoformat, required=True)
    p_am.add_argument("--confidence", type=float, required=True)
    p_am.add_argument("--tags")

    p_gr = sub.add_parser("grade", help="fill in results from game_logs")
    p_gr.add_argument("--espn", action="store_true",
                      help="then grade what is still pending from ESPN's final scores")
    p_rep = sub.add_parser("report", help="model vs you")
    p_rep.add_argument("--clean-only", action="store_true",
                       help="exclude predictions logged after the game")
    sub.add_parser("list", help="show every logged game")

    args = parser.parse_args()

    # `result` and `list` only touch the file; the rest need the database.
    if args.cmd == "result":
        row = record_result(args.home.upper(), args.away.upper(), args.date,
                            args.home_pts, args.away_pts)
        logger.info("graded: %s won", row["home"] if row["home_won"] else row["away"])
        attach_espn_closing()
        attach_closing_lines()
        attach_espn_closing_spreads()
        return
    if args.cmd == "closing":
        r = record_closing_odds(args.home.upper(), args.away.upper(), args.date,
                                args.home_odds, args.away_odds)
        logger.info("closing line stored: P(%s) %.1f%%", r["home"], 100 * r["closing_home_prob"])
        return
    if args.cmd == "amend":
        amend_backfilled(args.home.upper(), args.away.upper(), args.date, args.confidence, args.tags)
        logger.info("amended %s@%s %s", args.away.upper(), args.home.upper(), args.date)
        return
    if args.cmd == "list":
        list_log()
        return

    from wnba.db import SessionLocal
    db = SessionLocal()
    try:
        if args.cmd == "log":
            from wnba.doctor import warn_if_stale
            warn_if_stale()
            row = log_prediction(
                db, args.home.upper(), args.away.upper(), args.date,
                neutral=args.neutral,
                pick=args.pick.upper() if args.pick else None,
                confidence=args.confidence, tags=args.tags, note=args.note,
                home_out_players=args.home_out.split(",") if args.home_out else None,
                away_out_players=args.away_out.split(",") if args.away_out else None,
                injury_report=_live_report(db, args.date) if args.auto_injuries else None,
                home_odds=args.home_odds, away_odds=args.away_odds, bookmaker=args.bookmaker,
                spread=args.spread, spread_pick=args.spread_pick,
                home_spread_odds=args.home_spread_odds, away_spread_odds=args.away_spread_odds)
            backfill_auto_tags(LOG_PATH, team_games_for_tags(db), load_liked())
            p = row["model_home_prob"]
            pick = row["home"] if p >= 0.5 else row["away"]
            logger.info("logged %s@%s %s: model %s %.1f%%%s", row["away"], row["home"], row["game_date"],
                        pick, 100 * max(p, 1 - p),
                        " [backfilled: logged after game day]" if row["backfilled"] else "")
            if args.home_odds is not None:
                back_home = (args.pick.upper() == row["home"]) if args.pick else p >= 0.5
                odds, other = ((args.home_odds, args.away_odds) if back_home else (args.away_odds, args.home_odds))
                print(price_check(args.confidence, odds, other, p if back_home else 1 - p))
            s, m = row.get("home_spread"), row.get("model_home_margin")
            if s is not None and not pd.isna(s):
                pick = row.get("user_spread_pick")
                side = (pick == row["home"]) if pick else model_spread_side(m, s)
                if side is None:
                    print(f"spread: {_side_line(row['home'], row['away'], s, True)} | "
                          f"model margin equals the line; no side")
                else:
                    o = row.get("home_spread_odds") if side else row.get("away_spread_odds")
                    o = None if o is None or pd.isna(o) else float(o)
                    print(spread_price_check(m, s, row["home"], row["away"], side, o))
        elif args.cmd == "grade":
            graded, pending = grade_pending(db)
            if args.espn:
                from_espn, pending = grade_espn()
                graded += from_espn
            ml = attach_espn_closing()
            closing = attach_closing_lines()
            espn_spreads = attach_espn_closing_spreads()
            logger.info("graded %d, still pending %d; closing moneylines from ESPN %d, "
                        "closing spreads attached to %d (+%d from ESPN)",
                        graded, pending, ml, closing, espn_spreads)
        elif args.cmd == "report":
            report(db, clean_only=args.clean_only)
    finally:
        db.close()


if __name__ == "__main__":
    main()
