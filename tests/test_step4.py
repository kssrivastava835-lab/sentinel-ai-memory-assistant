from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from graph.builder import build_memory_graph
from graph.state import RuntimeContext
from security.guardrails import SlidingWindowRateLimiter, build_scoped_thread_id


class ChatInspectLLM:
    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    def invoke(self, messages):
        self.system_prompts.append(str(messages[0].content))
        return AIMessage(content=f"Reply #{len(self.system_prompts)}")


class StubSummaryLLM:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.calls: list[str] = []

    def invoke(self, messages):
        self.calls.append(str(messages[-1].content))
        return AIMessage(content=self.reply_text)


class FailingSummaryLLM:
    def invoke(self, _messages):
        raise RuntimeError("Simulated summarizer outage")


def test_summarization_prunes_old_messages_and_injects_context():
    store = InMemoryStore()
    graph = build_memory_graph(store=store)
    chat_llm = ChatInspectLLM()
    summary_llm = StubSummaryLLM(
        "User discussed building a FastAPI + LangGraph architecture."
    )
    limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)

    ctx = RuntimeContext(
        user_id="rahul",
        scoped_thread_id=build_scoped_thread_id("rahul", "sum_test"),
        llm=chat_llm,
        summary_llm=summary_llm,
        rate_limiter=limiter,
        max_input_chars=500,
        max_context_tokens=2000,
        summary_trigger_messages=4,
        summary_keep_recent=2,
        max_summary_chars=500,
    )
    cfg = {"configurable": {"thread_id": ctx.scoped_thread_id}, "recursion_limit": 10}

    # Turns 1 & 2 -> 4 messages total (at threshold, should NOT summarize yet)
    graph.invoke({"pending_input": "Turn 1: FastAPI setup"}, config=cfg, context=ctx)
    res2 = graph.invoke(
        {"pending_input": "Turn 2: LangGraph nodes"}, config=cfg, context=ctx
    )
    assert len(res2["messages"]) == 4
    assert len(summary_llm.calls) == 0

    # Turn 3 -> reaches 6 messages (> 4) -> summarizes oldest 4, keeps latest 2
    res3 = graph.invoke(
        {"pending_input": "Turn 3: Checkpointers"}, config=cfg, context=ctx
    )
    assert len(summary_llm.calls) == 1
    assert len(res3["messages"]) == 2
    assert "FastAPI + LangGraph" in res3["conversation_summary"]

    # Turn 4 -> assistant system prompt MUST contain <conversation_summary>
    graph.invoke({"pending_input": "Turn 4: Next step?"}, config=cfg, context=ctx)
    assert "<conversation_summary>" in chat_llm.system_prompts[-1]
    assert "FastAPI + LangGraph" in chat_llm.system_prompts[-1]


def test_summary_redacts_secrets_and_enforces_max_length():
    store = InMemoryStore()
    graph = build_memory_graph(store=store)
    chat_llm = ChatInspectLLM()
    leaked_long_summary = "Key is sk-1234567890abcdefghijklmnop " + ("detail " * 80)
    summary_llm = StubSummaryLLM(leaked_long_summary)
    limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)

    ctx = RuntimeContext(
        user_id="rahul",
        scoped_thread_id=build_scoped_thread_id("rahul", "sec_sum"),
        llm=chat_llm,
        summary_llm=summary_llm,
        rate_limiter=limiter,
        max_input_chars=500,
        max_context_tokens=2000,
        summary_trigger_messages=2,
        summary_keep_recent=2,
        max_summary_chars=120,
    )
    cfg = {"configurable": {"thread_id": ctx.scoped_thread_id}, "recursion_limit": 10}

    graph.invoke({"pending_input": "Turn 1"}, config=cfg, context=ctx)
    res2 = graph.invoke({"pending_input": "Turn 2"}, config=cfg, context=ctx)

    summary = res2["conversation_summary"]
    assert "sk-1234567890" not in summary
    assert "[REDACTED_API_KEY]" in summary
    assert len(summary) <= 120
    assert summary.endswith("...")


def test_summarizer_error_preserves_messages_safely():
    store = InMemoryStore()
    graph = build_memory_graph(store=store)
    chat_llm = ChatInspectLLM()
    limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)

    ctx = RuntimeContext(
        user_id="rahul",
        scoped_thread_id=build_scoped_thread_id("rahul", "err_sum"),
        llm=chat_llm,
        summary_llm=FailingSummaryLLM(),
        rate_limiter=limiter,
        max_input_chars=500,
        max_context_tokens=2000,
        summary_trigger_messages=2,
        summary_keep_recent=2,
    )
    cfg = {"configurable": {"thread_id": ctx.scoped_thread_id}, "recursion_limit": 10}

    graph.invoke({"pending_input": "Turn 1"}, config=cfg, context=ctx)
    res2 = graph.invoke({"pending_input": "Turn 2"}, config=cfg, context=ctx)

    # Messages must NOT be pruned if summarization failed
    assert len(res2["messages"]) == 4
    assert res2.get("conversation_summary", "") == ""
