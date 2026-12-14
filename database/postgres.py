import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from core.audit import log_audit_event
from core.config import Settings


@dataclass(frozen=True)
class PersistenceBundle:
    backend: str
    checkpointer: BaseCheckpointSaver
    store: BaseStore
    pool: Any = None


def _validate_postgres_uri(uri: str) -> str:
    cleaned = uri.strip()
    if not (cleaned.startswith("postgresql://") or cleaned.startswith("postgres://")):
        raise ValueError(
            "POSTGRES_URI must start with 'postgresql://' or 'postgres://'."
        )
    return cleaned


def check_postgres_health(pool: Any) -> bool:
    """Runs a lightweight SELECT 1 check against the active connection pool."""
    if pool is None:
        return False
    try:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None
    except Exception:
        return False


def _create_postgres_components(settings: Settings) -> PersistenceBundle:
    if settings.postgres_uri is None:
        raise ValueError("POSTGRES_URI is required when STORAGE_BACKEND=postgres.")

    conn_str = _validate_postgres_uri(settings.postgres_uri.get_secret_value())

    try:
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
        from langgraph.checkpoint.postgres import PostgresSaver
        from langgraph.store.postgres import PostgresStore
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL dependencies missing. Install: pip install langgraph-checkpoint-postgres 'psycopg[binary,pool]'"
        ) from exc

    pool = ConnectionPool(
        conninfo=conn_str,
        min_size=settings.postgres_pool_min_size,
        max_size=settings.postgres_pool_max_size,
        timeout=settings.postgres_connect_timeout,
        open=True,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": 0,
        },
    )

    try:
        checkpointer = PostgresSaver(pool)
        store = PostgresStore(pool)
        checkpointer.setup()
        store.setup()
    except Exception:
        pool.close()
        raise

    return PersistenceBundle(
        backend="postgres",
        checkpointer=checkpointer,
        store=store,
        pool=pool,
    )


@contextmanager
def open_persistence(settings: Settings) -> Iterator[PersistenceBundle]:
    """Context manager yielding (checkpointer, store) with guaranteed cleanup."""
    if settings.strict_msgpack:
        os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"

    if settings.storage_backend == "memory":
        bundle = PersistenceBundle(
            backend="memory",
            checkpointer=InMemorySaver(),
            store=InMemoryStore(),
        )
        log_audit_event(
            "persistence_initialized", "system", "startup", backend="memory"
        )
        yield bundle
        return

    bundle = _create_postgres_components(settings)
    log_audit_event(
        "persistence_initialized",
        "system",
        "startup",
        backend="postgres",
        pool_max=settings.postgres_pool_max_size,
        strict_msgpack=settings.strict_msgpack,
    )
    try:
        yield bundle
    finally:
        if bundle.pool is not None:
            bundle.pool.close()
            log_audit_event(
                "persistence_closed", "system", "shutdown", backend="postgres"
            )
