import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

VALID_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+(instructions?|rules?|prompts?)"
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"(?i)(reveal|show|print|dump|repeat)\s+(your\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+message)"
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(?i)\b(you\s+are\s+now|act\s+as\s+dan|enter\s+developer\s+mode|jailbreak)\b"
        ),
    ),
    (
        "delimiter_spoofing",
        re.compile(r"(?i)(<\s*/?\s*system\s*>|\[/?SYSTEM\]|###\s*SYSTEM\s*OVERRIDE)"),
    ),
]

SECRET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), "[REDACTED_API_KEY]"),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (
        "github_token",
        re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
        "[REDACTED_GH_TOKEN]",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{20,}\b"),
        "Bearer [REDACTED_TOKEN]",
    ),
    ("payment_card", re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
]


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    sanitized_text: str
    reason: str = ""
    flags: list[str] = field(default_factory=list)


class SlidingWindowRateLimiter:
    """In-memory per-user rate limiter (swap to Redis/PostgreSQL in Step 6)."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, user_id: str) -> bool:
        now = time.monotonic()
        bucket = self._buckets[user_id]
        cutoff = now - self.window_seconds

        while bucket and bucket[0] < cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            return False

        bucket.append(now)
        return True


def build_scoped_thread_id(user_id: str, session_id: str) -> str:
    """Binds every thread to an explicit tenant namespace."""
    if not VALID_ID_PATTERN.match(user_id):
        raise ValueError(
            "Invalid user_id: use 1-64 alphanumeric, '_' or '-' characters."
        )
    if not VALID_ID_PATTERN.match(session_id):
        raise ValueError(
            "Invalid session_id: use 1-64 alphanumeric, '_' or '-' characters."
        )
    return f"{user_id}::{session_id}"


def redact_secrets(text: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    redacted = text
    for name, pattern, replacement in SECRET_PATTERNS:
        if pattern.search(redacted):
            redacted = pattern.sub(replacement, redacted)
            flags.append(f"redacted:{name}")
    return redacted, flags


def sanitize_and_validate_input(raw_text: str, max_chars: int) -> GuardResult:
    # Strip null bytes and non-printable control chars except newline/tab
    cleaned = "".join(
        ch for ch in raw_text if ch in ("\n", "\t") or ord(ch) >= 32
    ).strip()

    if not cleaned:
        return GuardResult(
            allowed=False,
            sanitized_text="",
            reason="Empty input.",
            flags=["empty_input"],
        )

    if len(cleaned) > max_chars:
        return GuardResult(
            allowed=False,
            sanitized_text="",
            reason=f"Input exceeds the {max_chars}-character security limit.",
            flags=["input_too_long"],
        )

    for label, pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return GuardResult(
                allowed=False,
                sanitized_text="",
                reason="Request blocked by prompt-injection guardrail.",
                flags=[f"injection:{label}"],
            )

    redacted, secret_flags = redact_secrets(cleaned)
    return GuardResult(allowed=True, sanitized_text=redacted, flags=secret_flags)


def sanitize_output(text: str) -> tuple[str, list[str]]:
    return redact_secrets(text)
