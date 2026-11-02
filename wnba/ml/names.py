"""Matching a player's name from an injury report to the names in the box scores.

Reports and box scores spell names differently: accents, punctuation, "Jr.", and
players listed under another name (saved_lines.ALIASES). One rule for the props
projections and the winner model's missing minutes.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List

from wnba.scraping.saved_lines import ALIASES

SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv)\b")


def normalise(name: str) -> str:
    """Lower case, no accents or punctuation, no generational suffix."""
    plain = unicodedata.normalize("NFKD", name)
    plain = "".join(c for c in plain if not unicodedata.combining(c)).lower()
    plain = re.sub(r"[.'\u2019]", "", plain)
    plain = SUFFIX.sub(" ", re.sub(r"[-,]", " ", plain))
    return " ".join(plain.split())


_ALIASES = {normalise(k): v for k, v in ALIASES.items()}


def find_player(query: str, roster: Iterable[str]) -> List[str]:
    """The roster names `query` means: an exact match if there is one, else every
    name containing it. More than one result means ambiguous; the caller decides."""
    names = list(roster)
    q = normalise(query)
    q = normalise(_ALIASES.get(q, q))
    exact = [n for n in names if normalise(n) == q]
    return exact or [n for n in names if q and q in normalise(n)]
