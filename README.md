# Engram

A lightweight semantic memory system built on [Qdrant](https://qdrant.tech/) and [Ollama](https://ollama.com/). Designed for AI assistants and agents that need persistent, high-quality long-term memory.

Engram stores memories as vector embeddings, automatically maintains quality over time, and surfaces relevant context on demand.

---

## What it does

**Four-layer memory maintenance system:**

| Layer | Script | Runs | Purpose |
|-------|--------|------|---------|
| Quality Gate | `quality_gate.py` | Every 2h | Removes low-quality, redundant, or time-sensitive memories |
| TTL Decay | (built into quality gate) | Every 2h | Expires entries with time-relative language ("tomorrow", "currently") |
| Consolidation | `consolidate.py` | Every 4h | Merges near-duplicate memories via vector similarity |
| Arc Detection | (built into consolidation) | Every 4h | Preserves discovery→resolution arcs when merging |

**Supporting tools:**

- `analyze_metrics.py` — Daily stats report on memory health, sources, and patterns
- `bulk_import.py` — Seed Qdrant from existing markdown/text files
- `deduplicate.py` — One-shot deduplication pass

---

## Architecture

```
Your agent/app
     │
     ▼
Qdrant (vector DB)          ← stores all memories as embeddings
     │
     ├── quality_gate.py    ← removes garbage (pattern + LLM scoring)
     ├── consolidate.py     ← merges near-duplicates, preserves arcs
     └── analyze_metrics.py ← health reports
          │
          ├── Ollama (nomic-embed-text)    ← local embeddings
          └── LLM scorer (optional)        ← Taalas/OpenAI-compatible
```

**Key design choices:**
- No qdrant-client SDK — uses Qdrant's REST API directly via `urllib`/`requests`
- Local embeddings via Ollama `nomic-embed-text` (no API key needed for core functionality)
- LLM scoring for the quality gate is optional — falls back to pattern matching only
- Soft-delete: memories are flagged `forgotten: true`, never hard-deleted

---

## Requirements

- Python 3.9+
- [Qdrant](https://qdrant.tech/) running locally (Docker recommended)
- [Ollama](https://ollama.com/) with `nomic-embed-text` pulled
- Optional: an OpenAI-compatible LLM API for quality scoring (Taalas, Ollama, etc.)

```bash
pip install -r requirements.txt
```

```bash
# Start Qdrant
docker run -p 6333:6333 qdrant/qdrant

# Pull embedding model
ollama pull nomic-embed-text
```

---

## Setup

1. **Create your Qdrant collection**

```bash
curl -X PUT http://localhost:6333/collections/engram \
  -H 'Content-Type: application/json' \
  -d '{
    "vectors": {
      "size": 768,
      "distance": "Cosine"
    }
  }'
```

2. **Configure via environment variables**

```bash
cp .env.example .env
# Edit .env with your settings
source .env
```

3. **Seed from existing files (optional)**

```bash
python3 bulk_import.py --dir /path/to/your/memory/files
```

4. **Run maintenance scripts manually**

```bash
python3 quality_gate.py --lookback 100
python3 consolidate.py --lookback 100
python3 analyze_metrics.py
```

5. **Schedule via cron**

```cron
# Quality gate every 2 hours
0 */2 * * * cd /path/to/engram && python3 quality_gate.py --lookback 52

# Consolidation every 4 hours
0 */4 * * * cd /path/to/engram && python3 consolidate.py --lookback 100

# Daily metrics at 4am
15 4 * * * cd /path/to/engram && python3 analyze_metrics.py
```

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant instance URL |
| `QDRANT_COLLECTION` | `engram` | Collection name |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama instance URL |
| `EMBED_MODEL` | `nomic-embed-text:latest` | Embedding model |
| `LLM_SCORER_URL` | *(optional)* | OpenAI-compatible LLM for quality scoring |
| `LLM_API_KEY` | *(optional)* | API key for LLM scorer |
| `ENGRAM_LOG_DIR` | `~/.engram/logs` | Where to write decision logs |
| `ENGRAM_WORKSPACE` | `~/.engram` | Workspace for metrics/analysis |

---

## Memory schema

Each memory in Qdrant has these payload fields:

```json
{
  "text": "The actual memory text",
  "source": "auto_capture | manual | bulk_import | omi_pendant",
  "timestamp": "2026-02-25T22:00:00Z",
  "importance": 0.8,
  "confidence": 0.9,
  "forgotten": false,
  "lifecycle": "memory | history | scratchpad"
}
```

Optional enrichment fields added by the consolidator:
```json
{
  "discovery_context": "Original discovery text (when arc detected)",
  "consolidated_from": ["uuid1", "uuid2"]
}
```

---

## Quality gate logic

The quality gate runs two passes:

**Pass 1 — Hard reject patterns (fast, no LLM)**
Memories are immediately soft-deleted if they match patterns like:
- Pure system output (`Command exited with code...`)
- Raw log lines
- Single-word or near-empty entries
- Connectivity status (`WhatsApp reconnected`, `ping OK`)

**Pass 2 — LLM scoring (optional)**
Borderline entries are scored 1–10 by an LLM. Score < 5 → soft-delete.

**Protected class** — entries encoding behavioral/relational patterns (who someone is, how they work, recurring preferences) are never deleted regardless of score.

---

## Arc detection

When consolidating near-duplicates, if the older entry contains "process language" (blocked, trying, investigating) and the newer entry contains "resolution language" (fixed, confirmed, working), Engram detects this as a discovery→resolution arc and preserves the discovery context in the winner's payload instead of discarding it.

The moment of not-knowing-yet has value.

---

## License

MIT
