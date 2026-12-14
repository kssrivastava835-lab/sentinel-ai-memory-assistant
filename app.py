from pathlib import Path
from langchain_openai import ChatOpenAI

from core.config import get_settings
from database.postgres import check_postgres_health, open_persistence
from graph.builder import build_memory_graph
from graph.state import RuntimeContext
from memory.store import (
    delete_user_memory,
    load_user_memories,
    save_user_memory,
    search_user_memories,
    update_user_memory,
)
from rag.ingestion import (
    delete_user_document,
    ingest_document_file,
    list_user_documents,
)
from security.guardrails import SlidingWindowRateLimiter, build_scoped_thread_id


def create_llm(settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key.get_secret_value(),
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        max_tokens=settings.max_output_tokens,
    )


def main() -> None:
    settings = get_settings()
    llm = create_llm(settings)
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    workspace_root = Path(settings.rag_workspace_dir)
    workspace_root.mkdir(exist_ok=True)

    with open_persistence(settings) as persistence:
        store = persistence.store
        graph = build_memory_graph(
            checkpointer=persistence.checkpointer,
            store=store,
        )

        user_id = input("User ID (default: kshitij): ").strip() or "kshitij"
        session_id = input("Session ID (default: session_1): ").strip() or "session_1"
        scoped_thread_id = build_scoped_thread_id(user_id, session_id)

        print(
            f"\nSentinel Memory Assistant active | Backend: {persistence.backend.upper()} | Thread: {scoped_thread_id}"
        )
        print(
            "Commands: /remember <fact> | /memories | /search <q> | /update <id> <txt> | /delete <id>\n"
            "          /ingest <file_in_docs> | /docs | /deldoc <name> | /summary | /status | /switch <sess> | /user <uid> | /quit\n"
        )

        while True:
            try:
                raw = input("USER > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting safely.")
                break

            if not raw:
                continue
            if raw == "/quit":
                break
            if raw == "/status":
                snapshot = graph.get_state(
                    {"configurable": {"thread_id": scoped_thread_id}}
                )
                vals = snapshot.values if snapshot else {}
                mem_count = len(
                    load_user_memories(
                        store, user_id, limit=settings.max_memories_per_user
                    )
                )
                doc_count = len(list_user_documents(store, user_id))
                pg_ok = (
                    check_postgres_health(persistence.pool)
                    if persistence.backend == "postgres"
                    else "n/a"
                )
                print(
                    f"[Status] Backend={persistence.backend} | DBHealthy={pg_ok} | "
                    f"Thread={scoped_thread_id} | Messages={len(vals.get('messages', []))} | "
                    f"Memories={mem_count} | Docs={doc_count}\n"
                )
                continue
            if raw.startswith("/ingest "):
                rel_path = raw.split(maxsplit=1)[1].strip()
                ok, msg, _ = ingest_document_file(
                    store,
                    user_id,
                    rel_path,
                    workspace_root=workspace_root,
                    thread_id=scoped_thread_id,
                    max_file_bytes=settings.rag_max_file_bytes,
                    chunk_size=settings.rag_chunk_size,
                    chunk_overlap=settings.rag_chunk_overlap,
                    max_chunks_per_user=settings.max_rag_chunks_per_user,
                )
                print(f"[RAG {'OK' if ok else 'BLOCKED'}] {msg}\n")
                continue
            if raw == "/docs":
                docs = list_user_documents(store, user_id)
                if not docs:
                    print(
                        f"[Docs for {user_id}] None indexed yet. Put files in '{workspace_root}/' and run /ingest <file>.\n"
                    )
                else:
                    print(f"[Docs for {user_id}]")
                    for name, count in docs.items():
                        print(f"  - {name} ({count} chunks)")
                    print()
                continue
            if raw.startswith("/deldoc "):
                doc_name = raw.split(maxsplit=1)[1].strip()
                ok, msg = delete_user_document(
                    store, user_id, doc_name, thread_id=scoped_thread_id
                )
                print(f"[RAG {'OK' if ok else 'ERROR'}] {msg}\n")
                continue
            if raw == "/summary":
                snapshot = graph.get_state(
                    {"configurable": {"thread_id": scoped_thread_id}}
                )
                vals = snapshot.values if snapshot else {}
                msg_count = len(vals.get("messages", []))
                summary = vals.get("conversation_summary", "")
                print(f"[Thread: {scoped_thread_id} | Active messages: {msg_count}]")
                print(
                    f"[Summary] {summary or 'No summary yet (below trigger threshold).'}\n"
                )
                continue
            if raw.startswith("/remember "):
                fact = raw.split(maxsplit=1)[1].strip()
                ok, msg, _ = save_user_memory(
                    store,
                    user_id,
                    fact,
                    thread_id=scoped_thread_id,
                    max_chars=settings.max_memory_chars,
                    max_memories=settings.max_memories_per_user,
                )
                print(f"[Memory {'OK' if ok else 'BLOCKED'}] {msg}\n")
                continue
            if raw == "/memories":
                records = load_user_memories(
                    store, user_id, limit=settings.max_memories_per_user
                )
                if not records:
                    print(f"[Memories for {user_id}] None saved yet.\n")
                else:
                    print(f"[Memories for {user_id}]")
                    for r in records:
                        print(f"  - ({r.id}) [{r.category}] {r.content}")
                    print()
                continue
            if raw.startswith("/search "):
                query = raw.split(maxsplit=1)[1].strip()
                hits = search_user_memories(store, user_id, query, limit=5)
                if not hits:
                    print("[Search] No memories found.\n")
                else:
                    print(f"[Top matches for '{query}']")
                    for r in hits:
                        print(f"  - ({r.id}) [{r.category}] {r.content}")
                    print()
                continue
            if raw.startswith("/update "):
                parts = raw.split(maxsplit=2)
                if len(parts) < 3:
                    print("[Error] Usage: /update <memory_id> <new text>\n")
                    continue
                ok, msg, _ = update_user_memory(
                    store,
                    user_id,
                    parts[1].strip(),
                    parts[2].strip(),
                    thread_id=scoped_thread_id,
                    max_chars=settings.max_memory_chars,
                )
                print(f"[Memory {'OK' if ok else 'ERROR'}] {msg}\n")
                continue
            if raw.startswith("/delete "):
                mem_id = raw.split(maxsplit=1)[1].strip()
                ok, msg = delete_user_memory(
                    store, user_id, mem_id, thread_id=scoped_thread_id
                )
                print(f"[Memory {'OK' if ok else 'ERROR'}] {msg}\n")
                continue
            if raw.startswith("/switch "):
                new_session = raw.split(maxsplit=1)[1].strip()
                try:
                    scoped_thread_id = build_scoped_thread_id(user_id, new_session)
                    session_id = new_session
                    print(f"[Session switched -> {scoped_thread_id}]\n")
                except ValueError as err:
                    print(f"[Error] {err}\n")
                continue
            if raw.startswith("/user "):
                new_user = raw.split(maxsplit=1)[1].strip()
                try:
                    scoped_thread_id = build_scoped_thread_id(new_user, session_id)
                    user_id = new_user
                    print(f"[User switched -> {scoped_thread_id}]\n")
                except ValueError as err:
                    print(f"[Error] {err}\n")
                continue

            ctx = RuntimeContext(
                user_id=user_id,
                scoped_thread_id=scoped_thread_id,
                llm=llm,
                memory_llm=llm,
                summary_llm=llm,
                rate_limiter=rate_limiter,
                max_input_chars=settings.max_input_chars,
                max_context_tokens=settings.max_context_tokens,
                max_memories_per_user=settings.max_memories_per_user,
                max_memory_chars=settings.max_memory_chars,
                summary_trigger_messages=settings.summary_trigger_messages,
                summary_keep_recent=settings.summary_keep_recent,
                max_summary_chars=settings.max_summary_chars,
                rag_top_k=settings.rag_top_k,
                max_rag_chunks_per_user=settings.max_rag_chunks_per_user,
            )

            result = graph.invoke(
                {"pending_input": raw},
                config={
                    "configurable": {"thread_id": scoped_thread_id},
                    "recursion_limit": settings.recursion_limit,
                },
                context=ctx,
            )

            if result.get("security_flags"):
                print(f"[Security Notice] Flags: {', '.join(result['security_flags'])}")
            print(f"AI   > {result['last_response']}")
            if result.get("memory_actions"):
                print(f"[Memory Auto] {', '.join(result['memory_actions'])}")
            print()


if __name__ == "__main__":
    main()
