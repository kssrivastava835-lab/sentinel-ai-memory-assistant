import hashlib
from datetime import datetime, timezone
from pathlib import Path
from pydantic import BaseModel, Field
from langgraph.store.base import BaseStore

from core.audit import log_audit_event
from security.guardrails import INJECTION_PATTERNS, VALID_ID_PATTERN, redact_secrets

ALLOWED_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv", ".pdf"}


class DocumentChunk(BaseModel):
    chunk_id: str
    source: str
    chunk_index: int
    content: str
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def build_rag_namespace(user_id: str) -> tuple[str, str, str]:
    if not VALID_ID_PATTERN.match(user_id):
        raise ValueError("Invalid user_id for RAG namespace.")
    return ("users", user_id, "rag_chunks")


def resolve_safe_path(user_path: str, workspace_root: Path) -> Path:
    """Blocks path traversal (../) and disallows reading outside workspace_root."""
    root = workspace_root.resolve()
    raw = Path(user_path)
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()

    if not candidate.is_relative_to(root):
        raise ValueError("Access denied: file path escapes the allowed docs workspace.")
    if not candidate.exists() or not candidate.is_file():
        raise FileNotFoundError(f"File not found inside workspace: {user_path}")
    if candidate.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{candidate.suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
        )
    return candidate


def _read_file_text(file_path: Path, max_bytes: int) -> str:
    size = file_path.stat().st_size
    if size > max_bytes:
        raise ValueError(
            f"File exceeds {max_bytes}-byte security limit ({size} bytes)."
        )

    if file_path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "Install pypdf (`pip install pypdf`) to ingest PDF files."
            ) from exc
        reader = PdfReader(str(file_path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)

    return file_path.read_text(encoding="utf-8", errors="replace")


def chunk_text(
    text: str, *, chunk_size: int = 500, chunk_overlap: int = 80
) -> list[str]:
    """Splits text into overlapping chunks along paragraph/word boundaries."""
    cleaned = "".join(ch for ch in text if ch in ("\n", "\t") or ord(ch) >= 32).strip()
    if not cleaned:
        return []

    step = max(1, chunk_size - chunk_overlap)
    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            split_at = cleaned.rfind(" ", start + step // 2, end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start = max(start + 1, end - chunk_overlap)

    return chunks


def _has_indirect_injection(text: str) -> str | None:
    for label, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return label
    return None


def ingest_text_document(
    store: BaseStore,
    user_id: str,
    source_name: str,
    raw_text: str,
    *,
    thread_id: str = "rag_ingest",
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    max_chunks_per_user: int = 200,
) -> tuple[bool, str, dict]:
    """Chunks, sanitizes, screens for indirect injection, and stores chunks in the user's RAG namespace."""
    namespace = build_rag_namespace(user_id)
    existing = list(store.search(namespace, limit=max_chunks_per_user + 1))

    # Replace previous chunks from the same source_name cleanly
    existing_other = [
        item
        for item in existing
        if not (
            isinstance(item.value, dict) and item.value.get("source") == source_name
        )
    ]
    for item in existing:
        if isinstance(item.value, dict) and item.value.get("source") == source_name:
            store.delete(namespace, item.key)

    raw_chunks = chunk_text(
        raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    if not raw_chunks:
        return (
            False,
            f"Document '{source_name}' contains no readable text.",
            {"indexed": 0, "quarantined": 0},
        )

    available_slots = max(0, max_chunks_per_user - len(existing_other))
    if len(raw_chunks) > available_slots:
        log_audit_event(
            "rag_quota_exceeded",
            user_id,
            thread_id,
            source=source_name,
            limit=max_chunks_per_user,
        )
        return (
            False,
            f"RAG quota exceeded ({max_chunks_per_user} chunks max). Delete old documents first.",
            {"indexed": 0, "quarantined": 0},
        )

    indexed = 0
    quarantined = 0
    redacted_count = 0

    for idx, piece in enumerate(raw_chunks, start=1):
        injection_label = _has_indirect_injection(piece)
        if injection_label:
            quarantined += 1
            log_audit_event(
                "rag_chunk_quarantined",
                user_id,
                thread_id,
                source=source_name,
                chunk_index=idx,
                reason=f"indirect_injection:{injection_label}",
            )
            continue

        safe_piece, secret_flags = redact_secrets(piece)
        if secret_flags:
            redacted_count += 1

        digest = hashlib.sha256(
            f"{source_name}:{idx}:{safe_piece}".encode("utf-8")
        ).hexdigest()[:12]
        chunk_record = DocumentChunk(
            chunk_id=f"doc_{digest}",
            source=source_name,
            chunk_index=idx,
            content=safe_piece,
        )
        store.put(namespace, chunk_record.chunk_id, chunk_record.model_dump())
        indexed += 1

    log_audit_event(
        "rag_document_ingested",
        user_id,
        thread_id,
        source=source_name,
        indexed=indexed,
        quarantined=quarantined,
        redacted_chunks=redacted_count,
    )

    if indexed == 0:
        return (
            False,
            f"All {quarantined} chunk(s) in '{source_name}' were quarantined by indirect-injection guardrails.",
            {"indexed": 0, "quarantined": quarantined},
        )

    summary = f"Indexed {indexed} chunk(s) from '{source_name}'"
    if quarantined:
        summary += f" ({quarantined} poisoned chunk(s) quarantined)"
    if redacted_count:
        summary += f" ({redacted_count} chunk(s) had secrets redacted)"
    return (
        True,
        summary + ".",
        {"indexed": indexed, "quarantined": quarantined, "redacted": redacted_count},
    )


def ingest_document_file(
    store: BaseStore,
    user_id: str,
    user_path: str,
    *,
    workspace_root: Path,
    thread_id: str = "rag_ingest",
    max_file_bytes: int = 524288,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    max_chunks_per_user: int = 200,
) -> tuple[bool, str, dict]:
    try:
        safe_path = resolve_safe_path(user_path, workspace_root)
        text = _read_file_text(safe_path, max_bytes=max_file_bytes)
    except Exception as exc:
        log_audit_event("rag_file_rejected", user_id, thread_id, reason=str(exc))
        return False, f"Ingestion blocked: {exc}", {"indexed": 0, "quarantined": 0}

    rel_source = str(safe_path.relative_to(workspace_root.resolve())).replace("\\", "/")
    return ingest_text_document(
        store,
        user_id,
        rel_source,
        text,
        thread_id=thread_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_chunks_per_user=max_chunks_per_user,
    )


def list_user_documents(
    store: BaseStore, user_id: str, limit: int = 500
) -> dict[str, int]:
    namespace = build_rag_namespace(user_id)
    counts: dict[str, int] = {}
    for item in store.search(namespace, limit=limit):
        if isinstance(item.value, dict):
            src = str(item.value.get("source", "unknown"))
            counts[src] = counts.get(src, 0) + 1
    return dict(sorted(counts.items()))


def delete_user_document(
    store: BaseStore,
    user_id: str,
    source_name: str,
    *,
    thread_id: str = "rag_delete",
    limit: int = 500,
) -> tuple[bool, str]:
    namespace = build_rag_namespace(user_id)
    deleted = 0
    for item in list(store.search(namespace, limit=limit)):
        if isinstance(item.value, dict) and item.value.get("source") == source_name:
            store.delete(namespace, item.key)
            deleted += 1
    if deleted == 0:
        return False, f"Document '{source_name}' not found."
    log_audit_event(
        "rag_document_deleted", user_id, thread_id, source=source_name, chunks=deleted
    )
    return True, f"Deleted '{source_name}' ({deleted} chunk(s))."
