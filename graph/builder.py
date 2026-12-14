from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from graph.nodes import (
    assistant_node,
    input_guard_node,
    load_memory_node,
    manage_memory_node,
    output_guard_node,
    refusal_node,
    retrieve_docs_node,
    route_after_guard,
    summarize_conversation_node,
)
from graph.state import AgentState, RuntimeContext


def build_memory_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
):
    builder = StateGraph(AgentState, context_schema=RuntimeContext)

    builder.add_node("input_guard", input_guard_node)
    builder.add_node("load_memory", load_memory_node)
    builder.add_node("retrieve_docs", retrieve_docs_node)
    builder.add_node("assistant", assistant_node)
    builder.add_node("refusal", refusal_node)
    builder.add_node("output_guard", output_guard_node)
    builder.add_node("manage_memory", manage_memory_node)
    builder.add_node("summarize_conversation", summarize_conversation_node)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges(
        "input_guard",
        route_after_guard,
        {"load_memory": "load_memory", "refusal": "refusal"},
    )
    builder.add_edge("load_memory", "retrieve_docs")
    builder.add_edge("retrieve_docs", "assistant")
    builder.add_edge("assistant", "output_guard")
    builder.add_edge("output_guard", "manage_memory")
    builder.add_edge("manage_memory", "summarize_conversation")
    builder.add_edge("summarize_conversation", END)
    builder.add_edge("refusal", END)

    return builder.compile(
        checkpointer=checkpointer or InMemorySaver(),
        store=store or InMemoryStore(),
    )
