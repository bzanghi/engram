import uuid
from datetime import datetime, timezone

from .embeddings import embed_text
from .qdrant import QdrantClient
from .config import get_qdrant_config

# Module-level client — initialized once at import time
_qdrant_url, _qdrant_collection = get_qdrant_config()
qdrant_client = QdrantClient(_qdrant_url, _qdrant_collection)


def remember(text: str, source: str = "claude_code", importance: float = 0.7, metadata: dict | None = None) -> str:
    """Embed and store a memory in Qdrant.

    metadata is an optional dict merged into the Qdrant payload. Recognized fields:
      - lifecycle: "memory"|"synthesis"|"procedure"|"antipattern"|"task"
      - topics, related_to, covers_memory_ids, supersedes
      - core_claim, positions, decisions, open_questions
      - author_agent, role, confidence (provenance — always written, default None)

    lifecycle defaults to "synthesis" when source="consolidation", "memory" otherwise.
    metadata["lifecycle"] overrides this default if explicitly set.
    """
    vector = embed_text(text)
    point_id = str(uuid.uuid4())
    default_lifecycle = "synthesis" if source == "consolidation" else "memory"

    md = metadata or {}
    confidence = md.get("confidence")
    if confidence is not None:
        confidence = max(0.0, min(1.0, float(confidence)))

    payload = {
        "text": text,
        "source": source,
        "importance": importance,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "forgotten": False,
        "lifecycle": default_lifecycle,
        "author_agent": md.get("author_agent"),
        "role": md.get("role"),
        "confidence": confidence,
    }
    # Merge remaining metadata (excluding provenance keys we already handled,
    # which would otherwise be re-overwritten by the raw md.get("confidence")
    # without clamping)
    for k, v in md.items():
        if k not in ("author_agent", "role", "confidence"):
            payload[k] = v
    qdrant_client.upsert(point_id=point_id, vector=vector, payload=payload)
    return f"Memory stored (id: {point_id})"


def search(query: str, limit: int = 5) -> str:
    """Search Engram for memories relevant to query."""
    vector = embed_text(query)
    results = qdrant_client.search(vector, limit=limit)
    if not results:
        return "No memories found for that query."
    lines = []
    for r in results:
        score = round(r["score"], 3)
        text = r["payload"].get("text", "")
        source = r["payload"].get("source", "unknown")
        lines.append(f"[{score}] ({source}) {text}")
    return "\n".join(lines)


def search_by_provenance(query: str, role: str | None = None, author_agent: str | None = None, limit: int = 5) -> str:
    """Search Engram for memories, optionally filtered by role and/or author_agent.

    Returns the same formatted text as search(). With no filters, behaves like search()
    but goes through the search_with_filter path (still excludes forgotten records).
    """
    vector = embed_text(query)
    must = []
    if role is not None:
        must.append({"key": "role", "match": {"value": role}})
    if author_agent is not None:
        must.append({"key": "author_agent", "match": {"value": author_agent}})
    results = qdrant_client.search_with_filter(vector=vector, must_conditions=must, limit=limit)
    if not results:
        return "No memories found for that query."
    lines = []
    for r in results:
        score = round(r["score"], 3)
        text = r["payload"].get("text", "")
        source = r["payload"].get("source", "unknown")
        role_tag = r["payload"].get("role")
        suffix = f" [role: {role_tag}]" if role_tag else ""
        lines.append(f"[{score}] ({source}){suffix} {text}")
    return "\n".join(lines)


def create_task(
    description: str,
    role_required: str | None = None,
    priority: int = 5,
    author_agent: str | None = None,
    topics: list[str] | None = None,
    related_to: list[str] | None = None,
) -> str:
    """Create a claimable task on the blackboard.

    Returns the task ID. Tasks are stored as engram records with lifecycle="task",
    plus task_* metadata for state tracking. Use claim_task() / complete_task()
    to advance state. Use list_tasks() to query.
    """
    vector = embed_text(description)
    point_id = str(uuid.uuid4())
    priority = max(0, min(10, int(priority)))
    payload = {
        "text": description,
        "source": "blackboard",
        "importance": 0.8,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "forgotten": False,
        "lifecycle": "task",
        "author_agent": author_agent,
        "role": None,
        "confidence": None,
        "task_status": "pending",
        "task_role_required": role_required,
        "task_claimed_by": None,
        "task_claimed_at": None,
        "task_completed_at": None,
        "task_result_id": None,
        "task_priority": priority,
    }
    if topics is not None:
        payload["topics"] = topics
    if related_to is not None:
        payload["related_to"] = related_to
    qdrant_client.upsert(point_id=point_id, vector=vector, payload=payload)
    return point_id


def list_tasks(role: str | None = None, status: str | None = "pending", limit: int = 50) -> str:
    """List tasks on the blackboard.

    role: filter by task_role_required (None = any role)
    status: filter by task_status. Default "pending" (most common worker query).
            Pass "any" to skip status filter, or specific value ("claimed", "in_progress", "done", "failed").
    """
    must = [{"key": "lifecycle", "match": {"value": "task"}}]
    if role is not None:
        must.append({"key": "task_role_required", "match": {"value": role}})
    if status is not None and status != "any":
        must.append({"key": "task_status", "match": {"value": status}})

    points = qdrant_client.scroll_with_filter(must_conditions=must, limit=limit)
    if not points:
        return "No tasks found matching filter."

    # Sort by priority desc then timestamp asc (oldest pending high-pri first)
    def sort_key(p):
        pl = p["payload"]
        # Missing timestamp sorts last within priority bucket (not first as "" would do).
        return (-int(pl.get("task_priority", 0)), pl.get("timestamp") or "9999")

    points.sort(key=sort_key)

    lines = []
    for p in points:
        pl = p["payload"]
        prio = pl.get("task_priority", 5)
        st = pl.get("task_status", "?")
        rr = pl.get("task_role_required") or "any"
        cb = pl.get("task_claimed_by")
        claim_tag = f" claimed_by={cb}" if cb else ""
        lines.append(f"[p{prio}] [{st}] role={rr}{claim_tag} id={p['id']}: {pl.get('text', '')}")
    return "\n".join(lines)


def claim_task(task_id: str, agent_id: str) -> bool:
    """Attempt to claim a pending task. Returns True if our claim is the one visible after re-read.

    **Concurrency caveat (last-writer-wins):** This is NOT a true compare-and-swap.
    Qdrant lacks single-document transactions and our `set_payload` does not check
    pre-conditions. If two agents race the same task, the LATER patch wins on the
    payload, but BOTH agents may already have re-read their own claim before the
    other's patch lands — leading to a brief window where both think they won.
    Adequate for low-contention deployments (handful of agents). For high-contention
    or strict semantics, replace this with a filtered set_payload (Qdrant filter
    that requires task_status=='pending') or a Postgres-backed task table.

    Algorithm:
      1. Read task; verify it's a task and in "pending" state.
      2. Patch payload: status="claimed", claimed_by=agent_id, claimed_at=now.
      3. Re-read; verify claimed_by matches agent_id.

    Returns False if task missing, not-a-task, already claimed, agent_id is empty,
    or we lost a race (re-read shows different claimer).

    Raises RuntimeError if Qdrant rejects the patch (infrastructure error).
    """
    if not agent_id:
        return False

    points = qdrant_client.get_by_ids([task_id])
    if not points:
        return False
    p = points[0]
    pl = p["payload"]
    if pl.get("lifecycle") != "task":
        return False
    if pl.get("task_status") != "pending":
        return False

    now = datetime.now(timezone.utc).isoformat()
    try:
        qdrant_client.set_payload(
            point_id=task_id,
            payload={
                "task_status": "claimed",
                "task_claimed_by": agent_id,
                "task_claimed_at": now,
            },
        )
    except RuntimeError:
        # Qdrant rejected the patch; this is an infrastructure error, not a race loss.
        # Re-raise so callers can distinguish and retry/alert.
        raise

    # Re-read to verify our claim won (loser of race sees other agent's id)
    confirm = qdrant_client.get_by_ids([task_id])
    if not confirm:
        return False
    return confirm[0]["payload"].get("task_claimed_by") == agent_id


def complete_task(task_id: str, agent_id: str, result_id: str | None = None) -> bool:
    """Mark task done. Only the claiming agent may complete the task.

    result_id is the id of an artifact memory (or any record) representing the output.
    Returns True on success, False if task not found, not claimed by agent_id, or wrong state.
    """
    points = qdrant_client.get_by_ids([task_id])
    if not points:
        return False
    pl = points[0]["payload"]
    if pl.get("lifecycle") != "task":
        return False
    if pl.get("task_status") not in ("claimed", "in_progress"):
        return False
    if pl.get("task_claimed_by") != agent_id:
        return False

    now = datetime.now(timezone.utc).isoformat()
    qdrant_client.set_payload(
        point_id=task_id,
        payload={
            "task_status": "done",
            "task_completed_at": now,
            "task_result_id": result_id,
        },
    )
    return True


def fail_task(task_id: str, agent_id: str, reason: str) -> bool:
    """Mark task failed with a reason. Only the claiming agent may fail it."""
    points = qdrant_client.get_by_ids([task_id])
    if not points:
        return False
    pl = points[0]["payload"]
    if pl.get("lifecycle") != "task":
        return False
    if pl.get("task_status") not in ("claimed", "in_progress"):
        return False
    if pl.get("task_claimed_by") != agent_id:
        return False

    now = datetime.now(timezone.utc).isoformat()
    qdrant_client.set_payload(
        point_id=task_id,
        payload={
            "task_status": "failed",
            "task_completed_at": now,
            "task_failure_reason": reason,
        },
    )
    return True


def forget(memory_id: str) -> str:
    """Soft-delete a memory by ID (sets forgotten=True)."""
    qdrant_client.soft_delete(memory_id)
    return f"Memory {memory_id} marked as forgotten."


def get_context(topics: list[str], limit_per_topic: int = 3) -> str:
    """Search for multiple topics and return deduplicated, combined context."""
    seen_ids = set()
    all_results = []

    for topic in topics:
        vector = embed_text(topic)
        results = qdrant_client.search(vector, limit=limit_per_topic)
        for r in results:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                all_results.append(r)

    if not all_results:
        return "No relevant memories found."

    all_results.sort(key=lambda r: r["score"], reverse=True)

    lines = []
    for r in all_results:
        score = round(r["score"], 3)
        text = r["payload"].get("text", "")
        source = r["payload"].get("source", "unknown")
        lines.append(f"[{score}] ({source}) {text}")

    return "\n".join(lines)


def synthesize(topic: str) -> str:
    """Retrieve a structured web of episodic and synthesis records for a topic.

    Flow:
    1. Embed topic and search all non-forgotten records (top 10)
    2. Collect related_to IDs from top 5 results; fetch those by ID
    3. Deduplicate the combined set
    4. Partition into synthesis records (lifecycle=synthesis) and episodic records
    5. Return synthesis records first (most recent at top), then episodic chronologically
    """
    vector = embed_text(topic)
    results = qdrant_client.search_with_filter(vector=vector, must_conditions=[], limit=10)

    if not results:
        return "No memories found for that topic."

    # Collect related_to IDs from top 5 results
    linked_ids = []
    for r in results[:5]:
        linked_ids.extend(r["payload"].get("related_to", []))
    linked_ids = list(dict.fromkeys(linked_ids))

    # Fetch linked records by ID (filtering out forgotten records)
    linked = [
        r for r in qdrant_client.get_by_ids(linked_ids)
        if not r["payload"].get("forgotten", False)
    ] if linked_ids else []

    # Merge and deduplicate
    seen = {r["id"] for r in results}
    for r in linked:
        if r["id"] not in seen:
            seen.add(r["id"])
            results.append(r)

    # Partition by lifecycle
    synthesis_records = [r for r in results if r["payload"].get("lifecycle") == "synthesis"]
    episodic_records = [r for r in results if r["payload"].get("lifecycle") != "synthesis"]

    def by_timestamp(r):
        return r["payload"].get("timestamp", "")

    synthesis_records.sort(key=by_timestamp)
    episodic_records.sort(key=by_timestamp)

    lines = []

    if synthesis_records:
        lines.append("## Synthesis Records (current understanding)\n")
        for r in reversed(synthesis_records):  # Most recent synthesis first
            p = r["payload"]
            topics_str = ", ".join(p.get("topics", []))
            lines.append(f"[{p.get('timestamp', '')}] Topics: {topics_str}")
            covers = p.get("covers_memory_ids", [])
            if covers:
                lines.append(f"Covers: {', '.join(covers)}")
            lines.append(p.get("text", ""))
            lines.append("")

    if episodic_records:
        lines.append("## Episodic Records (supporting evidence)\n")
        for r in episodic_records:
            p = r["payload"]
            topics_str = ", ".join(p.get("topics", []))
            lines.append(f"[{p.get('timestamp', '')}] ({p.get('source', '')}) Topics: {topics_str}")
            if p.get("core_claim"):
                lines.append(f"Core claim: {p['core_claim']}")
            positions = p.get("positions", [])
            if positions:
                pos_str = " | ".join(f"{pos['person']}: {pos['stance']}" for pos in positions)
                lines.append(f"Positions: {pos_str}")
            decisions = p.get("decisions", [])
            if decisions:
                lines.append(f"Decisions: {'; '.join(decisions)}")
            open_q = p.get("open_questions", [])
            if open_q:
                lines.append(f"Open: {'; '.join(open_q)}")
            lines.append(p.get("text", ""))
            lines.append("")

    return "\n".join(lines).strip()


def retrieve_procedures(task: str, top_k: int = 3) -> str:
    """Retrieve procedures relevant to a task description."""
    vector = embed_text(task)
    results = qdrant_client.search_with_filter(
        vector=vector,
        must_conditions=[{"key": "lifecycle", "match": {"value": "procedure"}}],
        limit=top_k,
    )
    if not results:
        return "No matching procedures found."

    lines = ["## Relevant Procedures\n"]
    for r in results:
        p = r["payload"]
        lines.append(f"### {p.get('title', 'Untitled')}")
        for step in p.get("steps", []):
            intent = step.get("intent", "")
            approach = step.get("approach", "")
            line = f"- {intent}: {approach}"
            lines.append(line)
            for f in step.get("common_failures", []):
                lines.append(f"  ⚠️ Watch for: {f}")
        if p.get("success_criteria"):
            lines.append(f"✓ Success: {p['success_criteria']}")
        for fm in p.get("failure_modes", []):
            lines.append(f"✗ Failure mode: {fm}")
        rel = p.get("reliability_score", 0)
        used = p.get("use_count", 0)
        lines.append(f"(reliability: {rel}, used {used} times)")
        lines.append("")

    # Fire-and-forget use_count increment
    for r in results:
        try:
            current_count = r["payload"].get("use_count", 0)
            qdrant_client.set_payload(
                point_id=r["id"],
                payload={"use_count": current_count + 1},
            )
        except Exception:
            pass  # Don't block retrieval on tracking failure

    return "\n".join(lines)


def check_antipatterns(task: str, top_k: int = 3) -> str:
    """Check for anti-patterns relevant to a task description."""
    vector = embed_text(task)
    results = qdrant_client.search_with_filter(
        vector=vector,
        must_conditions=[{"key": "lifecycle", "match": {"value": "antipattern"}}],
        limit=top_k,
    )
    if not results:
        return "No matching anti-patterns found."

    lines = ["## ⚠️ Anti-Pattern Warnings\n"]
    for r in results:
        p = r["payload"]
        category = p.get("category", "general")
        lines.append(f"### [{category}] {p.get('title', 'Untitled')}")
        if p.get("warning"):
            lines.append(p["warning"])
        checklist = p.get("checklist", [])
        if checklist:
            lines.append("Checklist:")
            for item in checklist:
                lines.append(f"  - [ ] {item}")
        lines.append("")

    return "\n".join(lines)
