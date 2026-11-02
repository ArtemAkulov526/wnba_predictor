import os
from sqlalchemy import or_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from pathlib import Path

from wnba.paths import ENV_FILE
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base


def _load_dotenv(path: Path = ENV_FILE) -> None:
    """Minimal .env loader so credentials stay out of source control.

    Deliberately dependency-free; existing environment variables win.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# psycopg2 decodes server error text using the client encoding; without this
# a failed connection on a non-UTF-8 Windows locale raises UnicodeDecodeError
# and hides the actual error.
os.environ.setdefault("PGCLIENTENCODING", "UTF8")

DATABASE_URL = os.getenv("WNBA_DB_URL") or (
    "postgresql+psycopg2://"
    f"{os.getenv('PGUSER', 'postgres')}:{os.getenv('PGPASSWORD', 'postgres')}"
    f"@{os.getenv('PGHOST', 'localhost')}:{os.getenv('PGPORT', '5432')}"
    f"/{os.getenv('PGDATABASE', 'postgres')}"
)

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    connect_args={"client_encoding": "utf8"},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def upsert_statement(model, rows, constraint: str):
    """INSERT that updates a row already there when the source has changed it, so a later
    box-score correction is applied. Unchanged rows are not rewritten, so the result's rowcount
    is the rows new or changed. If a batch has one key twice, the last wins: Postgres refuses to
    update a row twice in one statement."""
    found = [c for c in model.__table__.constraints if c.name == constraint]
    if not found:
        raise ValueError(f"{model.__tablename__} has no constraint {constraint}")
    keys = [c.name for c in found[0].columns]
    unique = list({tuple(row[k] for k in keys): row for row in rows}.values())
    stmt = pg_insert(model).values(unique)
    columns = [c for c in unique[0] if c not in keys]
    return stmt.on_conflict_do_update(
        constraint=constraint,
        set_={c: stmt.excluded[c] for c in columns},
        where=or_(*[getattr(model, c).is_distinct_from(stmt.excluded[c]) for c in columns]))
