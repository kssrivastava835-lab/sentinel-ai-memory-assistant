import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

_logger = logging.getLogger("memory_assistant.audit")
_logger.setLevel(logging.INFO)
_logger.propagate = False

if not _logger.handlers:
    handler = logging.FileHandler(LOG_DIR / "audit.jsonl", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(handler)


def hash_identifier(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def log_audit_event(event: str, user_id: str, thread_id: str, **details: Any) -> None:
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "user_hash": hash_identifier(user_id),
        "thread_hash": hash_identifier(thread_id),
        **details,
    }
    _logger.info(json.dumps(payload, default=str))
