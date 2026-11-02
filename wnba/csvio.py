"""Safe CSV writes for the logs and archives in data/."""
import csv
import os
import time
from pathlib import Path

import pandas as pd


def write_csv(df: pd.DataFrame, path: Path, retries: int = 20, wait: float = 0.5) -> None:
    """Write via a temp file and an atomic rename.

    A crash mid-save cannot leave a half-written file. OneDrive (or an editor
    with the file open) briefly locks files while syncing them, so the rename
    is retried for up to ~10 seconds before giving up.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(wait)


def add_column(path: Path, name: str, value_of, retries: int = 20, wait: float = 0.5,
               replace: bool = False) -> bool:
    """Append a column to a CSV without touching a byte of the others. Pandas would
    reformat numbers, so this works on the text. `value_of` gets each row as a dict of
    strings. Does nothing if the column is already there, unless `replace`, which rewrites
    that column only. Returns whether it wrote anything."""
    path = Path(path)
    raw = path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    rows = list(csv.reader(raw.decode("utf-8").splitlines()))
    header, body = rows[0], rows[1:]
    if name in header and not replace:
        return False
    at = header.index(name) if name in header else None
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator=newline)
        writer.writerow(header if at is not None else header + [name])
        for row in body:
            value = value_of(dict(zip(header, row)))
            writer.writerow(row[:at] + [value] + row[at + 1:] if at is not None else row + [value])
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(wait)
    return True
