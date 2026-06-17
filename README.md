# Engram

Engram is a lightweight semantic memory system for AI agents. It stores memories as Qdrant vectors, exposes a small Python API and MCP server, and supports higher-level memory patterns like synthesis records, procedural memory, anti-pattern warnings, and multi-agent blackboard tasks.

The current architecture is intentionally simple and local-first:

- **Qdrant** stores vectors and payload metadata.
- **Ollama** generates embeddings by default using `nomic-embed-text`.
- **MCP** exposes Engram tools to agent runtimes over stdio.
- **Soft deletion** marks memories as `forgotten: true`; searches exclude them without destroying the underlying record.
- **Consolidation is semantic, not automatic decay**: old records do not fade by age today. Agents can write newer `synthesis` records that summarize current understanding while preserving episodic evidence underneath.

---

## What it does

### Core memory

- `engram_remember` stores a memory with source, importance, timestamp, lifecycle, provenance, and optional structured metadata.
- `engram_search` performs vector similarity search over non-forgotten records.
- `engram_get_context` searches several topics and returns deduplicated context.
- `engram_forget` soft-deletes a memory by setting `forgotten: true`.

### Synthesis memory

Engram distinguishes raw/episodic records from synthesized understanding:

- `lifecycle: "memory"` — an individual fact, event, observation, or conversation-derived episode.
- `lifecycle: "synthesis"` — current accumulated understanding of a topic.
- `related_to`, `covers_memory_ids`, and `supersedes` connect synthesis records back to their evidence.
- `engram_synthesize(topic)` retrieves synthesis records first, then supporting episodic records with structured fields like positions, decisions, and open questions.

This gives agents the evidence trail without forcing every future query to reason from raw snippets.

### Procedural memory

Engram can store reusable procedures and warnings:

- `lifecycle: "procedure"` records repeatable workflows with steps, common failures, success criteria, reliability, and use count.
- `lifecycle: "antipattern"` records known failure patterns to check before starting similar work.
- `promem_retrieve(task)` fetches relevant procedures and increments `use_count`.
- `promem_check(task)` fetches relevant anti-pattern warnings.

### Multi-agent blackboard

Engram also supports claimable task records for small multi-agent systems:

- `lifecycle: "task"`
- `engram_create_task` creates pending work.
- `engram_list_tasks` lists tasks by status and required role.
- `engram_claim_task` claims pending work.
- `engram_complete_task` and `engram_fail_task` close work.

The task implementation uses Qdrant payload patches with a re-read verification step. This is adequate for low-contention personal/agent deployments, but it is not a true database transaction. High-contention deployments should move task claims to a transactional store or use Qdrant filtered updates with strict preconditions.

---

## Architecture

```text
Agent runtime / MCP client
        │
        ▼
engram_api.main          MCP stdio server
        │
        ▼
engram_api.memory        memory, synthesis, ProMem, task helpers
        │
        ├── engram_api.embeddings  → Ollama /v1/embeddings
        └── engram_api.qdrant      → Qdrant REST API
                 │
                 ▼
              Qdrant
```

Design choices:

- Uses Qdrant REST directly; no `qdrant-client` SDK required.
- Embeddings are local by default through Ollama.
- Configuration is environment-variable based for safe public distribution.
- Secrets are not committed; inject them through your runtime if you put Qdrant behind authentication or a private network.
- Memory quality is maintained through explicit writes, synthesis, and soft deletion — not hidden automatic deletion.

---

## Requirements

- Python 3.11+ recommended
- Qdrant running locally or reachable over the network
- Ollama with `nomic-embed-text` pulled
- Optional: an MCP-compatible agent runtime

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Start local dependencies:

```bash
# Start Qdrant
mkdir -p .qdrant_storage
docker run --rm -p 6333:6333 -v "$PWD/.qdrant_storage:/qdrant/storage" qdrant/qdrant

# Pull embedding model
ollama pull nomic-embed-text
```

Create the collection:

```bash
curl -X PUT http://localhost:6333/collections/engram \
  -H 'Content-Type: application/json' \
  -d '{"vectors":{"size":768,"distance":"Cosine"}}'
```

---

## Configuration

Copy the sample file and edit if needed:

```bash
cp .env.example .env
. .env
```

Variables:

- `QDRANT_URL` — default `http://localhost:6333`
- `QDRANT_COLLECTION` — default `engram`
- `OLLAMA_URL` — default `http://localhost:11434`
- `EMBED_MODEL` — default `nomic-embed-text:latest`
- `ENGRAM_DISABLED` — set to any non-empty, non-zero value to disable callers that honor this flag

If your Qdrant instance requires authentication, inject secrets through your deployment runtime and extend `engram_api.qdrant.QdrantClient` headers accordingly. Do not commit real API keys or private hostnames.

---

## Using the Python API

```python
from engram_api import memory

memory.remember(
    text="User prefers concise technical summaries with explicit caveats.",
    source="agent",
    importance=0.8,
    metadata={
        "topics": ["user-preferences"],
        "author_agent": "assistant-a",
        "role": "curator",
        "confidence": 0.9,
    },
)

print(memory.search("communication preferences", limit=3))
print(memory.synthesize("user-preferences"))
```

---

## Running the MCP server

```bash
python -m engram_api.main
```

Example MCP configuration shape:

```json
{
  "mcpServers": {
    "engram-api": {
      "command": "python",
      "args": ["-m", "engram_api.main"],
      "env": {
        "QDRANT_URL": "http://localhost:6333",
        "QDRANT_COLLECTION": "engram",
        "OLLAMA_URL": "http://localhost:11434",
        "EMBED_MODEL": "nomic-embed-text:latest"
      }
    }
  }
}
```

---

## Memory schema

Common payload fields:

```json
{
  "text": "The memory content or synthesized understanding",
  "source": "agent | scheduled_task | consolidation | bulk_import | sensor | manual",
  "importance": 0.7,
  "timestamp": "2026-04-12T23:00:00+00:00",
  "forgotten": false,
  "lifecycle": "memory | synthesis | procedure | antipattern | task",
  "topics": ["topic-a"],
  "related_to": ["memory-id"],
  "covers_memory_ids": ["memory-id"],
  "supersedes": "prior-synthesis-id",
  "core_claim": "Short statement of the central claim",
  "positions": [{"person": "stakeholder", "stance": "position or concern"}],
  "decisions": ["decision made"],
  "open_questions": ["question still unresolved"],
  "author_agent": "agent-id",
  "role": "researcher | builder | curator",
  "confidence": 0.9
}
```

Task-only fields:

```json
{
  "task_status": "pending | claimed | in_progress | done | failed",
  "task_role_required": "builder",
  "task_claimed_by": "agent-id",
  "task_claimed_at": "2026-04-12T23:00:00+00:00",
  "task_completed_at": null,
  "task_result_id": "memory-id",
  "task_priority": 5,
  "task_failure_reason": "optional reason when failed"
}
```

Procedure fields:

```json
{
  "title": "Procedure title",
  "steps": [
    {
      "intent": "What this step accomplishes",
      "approach": "How to do it",
      "common_failures": ["Known pitfall"]
    }
  ],
  "success_criteria": "How to know it worked",
  "failure_modes": ["Known failure mode"],
  "reliability_score": 0.85,
  "use_count": 3
}
```

---

## Search and decay semantics

Engram currently ranks search results by Qdrant vector similarity, while filtering out `forgotten: true` records. The stored `importance`, `confidence`, `timestamp`, and `use_count` fields are available for future ranking policies, but the default search path does not apply a time-decay curve.

Implications:

- A ten-month-old record can still rank highly if it is semantically close.
- `importance` is metadata today, not an automatic retrieval boost.
- Durable updates should be written as newer `synthesis` records rather than relying on old episodic records to disappear.
- Explicit forgetting is done through soft deletion.

A future ranking layer could combine vector score, importance, confidence, recency, and use reinforcement, but this repository keeps retrieval transparent and predictable.

---

## Tests

```bash
python -m pytest tests -q
```

Current test coverage includes:

- memory payload construction and metadata merging
- synthesis retrieval ordering and related-memory traversal
- procedural memory retrieval/use count updates
- anti-pattern retrieval
- blackboard task lifecycle helpers
- Qdrant REST request construction
- embedding request behavior

---

## Legacy maintenance scripts

The original repository scripts remain available:

- `bulk_import.py` — seed Qdrant from markdown/text files
- `deduplicate.py` — one-shot deduplication pass
- `consolidate.py` — merge near-duplicate records
- `quality_gate.py` — identify low-quality records for soft deletion
- `analyze_metrics.py` — memory health reporting

These scripts predate the MCP package and may be useful for batch maintenance or migration workflows. Prefer `engram_api` for new integrations.

---

## License

MIT
