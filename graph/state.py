from dataclasses import dataclass
from typing import Annotated, Any
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from security.guardrails import SlidingWindowRateLimiter


@dataclass(frozen=True)
class RuntimeContext:
    """Immutable per-run dependencies (never serialized into checkpoints)."""

    user_id: str
    scoped_thread_id: str
    llm: Any
    rate_limiter: SlidingWindowRateLimiter
    max_input_chars: int
    max_context_tokens: int
    memory_llm: Any = None
    summary_llm: Any = None
    max_memories_per_user: int = 50
    max_memory_chars: int = 300
    memory_top_k: int = 5
    summary_trigger_messages: int = 8
    summary_keep_recent: int = 4
    max_summary_chars: int = 1200
    rag_top_k: int = 3
    max_rag_chunks_per_user: int = 200
    rag_min_score: float = 0.15


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    pending_input: str
    blocked: bool
    block_reason: str
    security_flags: list[str]
    long_term_memories: list[str]
    retrieved_docs: list[str]
    memory_actions: list[str]
    conversation_summary: str
    last_response: str
