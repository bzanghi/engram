#!/usr/bin/env python3
"""
Engram Quality Gate
====================
Audits recent auto-capture memories in Qdrant and soft-deletes low-quality entries.
Runs as a periodic cron job (every 2 hours via cron or manually).

Rejection criteria:
  1. Hard-reject patterns (regex) — fast path, no LLM needed
  2. LLM scoring — borderline entries scored 1-10; < 5 gets soft-deleted

Soft-delete = sets `forgotten: true` in Qdrant payload (recoverable, matches Engram's own delete logic).
Logs every decision to ~/.engram/logs/quality-gate.jsonl
"""

import json
import re
import sys
import time
import datetime
import argparse
import logging
import os
from pathlib import Path

import requests

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
QDRANT_URL = "http://localhost:6333"
COLLECTION = "engram"
OLLAMA_URL = "http://127.0.0.1:11434"          # fallback only

# Primary: Taalas — ~2100 tok/s, OpenAI-compatible, Llama 3.1 8B, free
TAALAS_URL = "https://api.taalas.com"
TAALAS_KEY = os.environ.get("TAALAS_API_KEY", "")  # or set LLM_API_KEY in env
TAALAS_MODEL = "default"

SCORE_MODEL = "llama3.1:8b"     # local fallback model name (Ollama)

LOG_PATH = Path(os.environ.get("ENGRAM_LOG_DIR", str(Path.home() / ".engram" / "logs"))) / "quality-gate.jsonl"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# Only audit entries newer than this many hours (don't re-scan old good memories repeatedly)
DEFAULT_LOOKBACK_HOURS = 48
# Sources to audit (skip bulk-import, manual — those are intentional)
AUDIT_SOURCES = {"auto-capture"}
# Hard-reject: entries matching any of these patterns are deleted without LLM scoring
HARD_REJECT_PATTERNS = [
    # Meta-commentary about Engram/memory pipeline itself
    r"(engram system|omi importer|memory pipeline|omi batch|batch import).{0,30}(prevented|skipped|stored|imported|duplicate|completed|failed|error)",
    r"user attempted to (store|save|add) a memory",
    r"(work meeting|omi device).{0,20}context memory",
    r"^(memory|reminder|note) (was |has been )?(saved|stored|set|created)\.?$",
    # Status/action confirmations — sentence ends with the verb (no trailing detail)
    r"^\w[\w\s]+ (was|were|has been|have been) (implemented|deployed|completed|removed|deleted|installed|enabled|disabled)\.?$",
    r"^(async|sync|background) (processing|operation|task) was (implemented|started|completed)",
    r"^(subagent|cron job|reminder|task|job) (was )?(spawned|scheduled|added|saved|created|fired|triggered) on ",
    # Git noise
    r"^\d+ files? (were |was )?(modified|changed|updated|deleted)",
    r"commit [0-9a-f]{6,} (was |has been )?(pushed|merged|deployed|verified|succeeded)",
    r"^pushed \d+ change",         # "Pushed 27 changes (Feb 25..."
    r"\+\d+/-\d+",                 # diff stats like +512/-110
    # Pure "X reconnected/disconnected" status
    r"^\w[\w\s]+ (reconnected|disconnected|restarted|reloaded) at \d",
    # Self-referential assistant meta — ONLY when there's an explicit assistant subject
    r"^(i|the assistant|assistant|agent) (saved|stored|noted|recorded|will remember|remembered)",
    r"reminded (to|me) ",
]
COMPILED_HARD_REJECT = [re.compile(p, re.IGNORECASE) for p in HARD_REJECT_PATTERNS]

# Hard-reject short entries below this character count (fragments, UUIDs, etc.)
# 20 = short enough to catch "Latency is 25ms" / "No positions held yet" but keep "-15% stops on all positions"
MIN_CHARS = 20
# Additional short-entry patterns that are still short but valuable (keep them)
SHORT_KEEP_EXCEPTIONS = [
    r"^[A-Z]{2,6}[\d.]+",  # version strings like "TSM $380" — actually useful
]
COMPILED_SHORT_KEEP = [re.compile(p) for p in SHORT_KEEP_EXCEPTIONS]

# LLM scoring: reject entries scoring below this threshold
# 3 = only clear garbage (1-2); tuned down from 4 to reduce false positives on technical facts
LLM_REJECT_BELOW = 3
# Only LLM-score entries if we have fewer than this many to check (rate limiting)
LLM_MAX_BATCH = 40

# ── TTL/Decay ─────────────────────────────────────────────────────────────────
# Pattern → max age in hours before soft-delete. Matches against entry text.
# Only applied to entries OLDER than the specified age.
TTL_RULES: list[tuple[str, int]] = [
    # Weather/environmental readings expire fast (pointless after a day)
    # Require a degree symbol or explicit weather context to avoid matching model temperature
    (r"(weather|forecast|humidity|rain|snow).{0,40}(is|was|at|of)\s+\d", 24),
    (r"\d+[°º](F|C)\b", 24),   # explicit temperature with degree symbol
    # Specific time-anchored today/tomorrow references
    (r"\b(today|tomorrow)\b.{0,60}\b(is|will be|at|on)\b", 7 * 24),
    # Day-of-week without year (ephemeral scheduling context)
    (r"\b(this (monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", 10 * 24),
    # Transient connectivity status (not useful after a few days)
    (r"\b(reconnected|disconnected|went (offline|online)|is (back online|down))\b", 3 * 24),
    # "Right now / currently" framing without concrete fact
    (r"^(right now|currently|at the moment)[,:]?\s+\w", 14 * 24),
    # School day / no-school day (calendar noise)
    (r"\b(no[- ]school|early (release|dismissal)|school (is |was )?(closed|open|canceled))\b", 7 * 24),
    # Process/agent is running status messages
    (r"\b(process|agent|service|server|loop) (is|was) (running|active|online|idle)\b", 5 * 24),
]
COMPILED_TTL_RULES = [(re.compile(p, re.IGNORECASE), max_age_h) for p, max_age_h in TTL_RULES]

# ── Behavioral/Relational Pattern Protection ──────────────────────────────────
# Entries matching these patterns represent *knowledge about a person or relationship*
# rather than facts about the world. Specificity is not the right measure here —
# "User contacts me when feeling stuck" is more important than "Endpoint is port 8787"
# even though it would score lower on any specificity heuristic.
# These get a hard floor in LLM scoring — never deleted by the quality gate.
BEHAVIORAL_PROTECT_PATTERNS = [
    r"\b(user|person).{0,40}(when|tends to|usually|often|prefers|likes|dislikes|feels|reaches out)",
    r"\b(user|person).{0,40}(contacts|messages|asks) (me|assistant|agent).{0,30}(when|after|during|before)",
    r"\b(user|person) (is|was|feels|felt|gets|got).{0,30}(stressed|frustrated|stuck|proud|excited|worried|anxious|happy)",
    r"(relationship|dynamic|pattern) (between|with) (user|person|assistant|agent)",
    r"\b(user|person).{0,20}(trust|trusts|trusted).{0,20}(me|assistant|agent|this)",
    r"\b(family|child|spouse|partner|coworker|friend).{0,40}(prefers|likes|loves|hates|needs|tends to)",
    r"\bpersonality\b.{0,30}(user|person|family|child|spouse|partner|coworker|friend)",
]
COMPILED_BEHAVIORAL = [re.compile(p, re.IGNORECASE) for p in BEHAVIORAL_PROTECT_PATTERNS]

def is_behavioral_knowledge(text: str) -> bool:
    """Returns True if this entry encodes relational/behavioral knowledge about a person."""
    return any(pat.search(text) for pat in COMPILED_BEHAVIORAL)


# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("quality-gate")


def log_decision(entry_id: str, text: str, source: str, action: str, reason: str, score: float | None = None):
    record = {
        "ts": datetime.datetime.now().isoformat(),
        "id": entry_id,
        "source": source,
        "action": action,   # "soft-delete" | "keep" | "skip"
        "reason": reason,
        "score": score,
        "text_preview": text[:120],
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Qdrant helpers
# ──────────────────────────────────────────────────────────────────────────────
def scroll_collection(limit: int = 250, offset=None, hours: int = DEFAULT_LOOKBACK_HOURS):
    """Scroll collection for recent, non-forgotten auto-capture entries."""
    cutoff_ms = int((time.time() - hours * 3600) * 1000)
    body = {
        "limit": limit,
        "with_payload": True,
        "with_vector": False,
        "filter": {
            "must": [
                {"key": "forgotten", "match": {"value": False}},
            ],
            "should": [
                {"key": "source", "match": {"value": s}} for s in AUDIT_SOURCES
            ],
        },
    }
    if offset:
        body["offset"] = offset
    
    resp = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/scroll",
        json=body,
        timeout=15,
    )
    resp.raise_for_status()
    result = resp.json().get("result", {})
    points = result.get("points", [])
    # Filter by timestamp here (Qdrant range filter requires integer field setup)
    recent = [p for p in points if p["payload"].get("timestamp", 0) >= cutoff_ms]
    return recent, result.get("next_page_offset")


def soft_delete(entry_id: str):
    """Set forgotten=true on a Qdrant point (matches Engram's own delete logic)."""
    resp = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/payload",
        json={
            "payload": {"forgotten": True},
            "points": [entry_id],
        },
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


# ──────────────────────────────────────────────────────────────────────────────
# Rejection logic
# ──────────────────────────────────────────────────────────────────────────────
def is_hard_reject(text: str) -> str | None:
    """Returns rejection reason string if hard-rejected, else None."""
    stripped = text.strip()
    
    # Too short
    if len(stripped) < MIN_CHARS:
        # Check short-keep exceptions
        if any(pat.search(stripped) for pat in COMPILED_SHORT_KEEP):
            return None
        return f"too_short ({len(stripped)} chars)"
    
    # Pattern match
    for pat in COMPILED_HARD_REJECT:
        if pat.search(stripped):
            return f"pattern:{pat.pattern[:50]}"
    
    return None


def is_ttl_expired(text: str, timestamp_ms: int) -> str | None:
    """Returns reason string if the entry has exceeded its TTL, else None."""
    age_hours = (time.time() * 1000 - timestamp_ms) / (1000 * 3600)
    for pat, max_age_h in COMPILED_TTL_RULES:
        if pat.search(text) and age_hours > max_age_h:
            return f"ttl_expired:{max_age_h}h_rule"
    return None


def llm_score_batch(entries: list[dict]) -> dict[str, float]:
    """
    Ask GLM to score a batch of memory entries for quality.
    Returns dict of {entry_id: score (1-10)}.
    """
    if not entries:
        return {}
    
    numbered = "\n".join(
        f"{i+1}. {e['text'][:150]}" for i, e in enumerate(entries)
    )
    
    prompt = f"""You are auditing a personal AI assistant's long-term memory store.
The user is a software/AI engineer who works in healthcare tech, runs trading systems, manages a smart home, and has a family.
Relevant domains: software development, trading/investing, home automation, healthcare AI, family scheduling.

Rate each memory entry 1-10 for **long-term usefulness** (would this help the assistant answer a question months from now?):

10 = Specific fact with names, numbers, dates, technical details — highly actionable
 7 = Useful context about a person, system, or ongoing project
 5 = Mildly useful; captures state but not deeply specific
 3 = Vague, ephemeral, or redundant with obviously available context
 2 = Clearly dated/transient (specific to today), or pure process noise
 1 = Meta-commentary, status update, or AI self-reference — zero long-term value

Err on the side of KEEPING (score ≥ 3) unless it's obviously worthless.

Entries to rate:
{numbered}

Reply with ONLY a JSON object mapping entry number to score. Example:
{{"1": 8, "2": 3, "3": 6}}

No explanation needed."""

    def _parse_scores(raw: str, entries: list[dict]) -> dict[str, float]:
        pairs = re.findall(r'"(\d+)"\s*:\s*(\d+(?:\.\d+)?)', raw)
        if not pairs:
            return {}
        scores_raw = {k: float(v) for k, v in pairs}
        result = {}
        for i, entry in enumerate(entries):
            key = str(i + 1)
            if key in scores_raw:
                try:
                    result[entry["id"]] = float(scores_raw[key])
                except (ValueError, TypeError):
                    pass
        return result

    # ── Primary: Taalas (OpenAI-compatible, ~2100 tok/s, free) ──────────────
    try:
        resp = requests.post(
            f"{TAALAS_URL}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {TAALAS_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": TAALAS_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 600,
            },
            timeout=20,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        result = _parse_scores(raw, entries)
        if result:
            log.debug(f"LLM scoring via Taalas ({len(result)} entries scored)")
            return result
        log.warning(f"Taalas scoring: no scores parsed from: {raw[:200]}")
    except Exception as e:
        log.warning(f"Taalas scoring failed ({e}), falling back to Ollama")

    # ── Fallback: local Ollama (llama3.1:8b) ────────────────────────────────
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": SCORE_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 600},
            },
            timeout=60,
        )
        resp.raise_for_status()
        raw = resp.json().get("message", {}).get("content", "").strip()
        result = _parse_scores(raw, entries)
        if result:
            return result
        log.warning(f"Ollama scoring: no scores parsed from: {raw[:200]}")
    except Exception as e:
        log.warning(f"Ollama scoring also failed: {e}")

    return {}


# ──────────────────────────────────────────────────────────────────────────────
# Main audit loop
# ──────────────────────────────────────────────────────────────────────────────
def run_audit(
    lookback_hours: int = DEFAULT_LOOKBACK_HOURS,
    dry_run: bool = False,
    skip_llm: bool = False,
    verbose: bool = False,
) -> dict:
    stats = {
        "scanned": 0,
        "hard_rejected": 0,
        "ttl_expired": 0,
        "behavioral_protected": 0,
        "llm_rejected": 0,
        "kept": 0,
        "errors": 0,
    }
    
    log.info(f"Starting quality gate audit (lookback={lookback_hours}h, dry_run={dry_run}, skip_llm={skip_llm})")
    
    all_points = []
    offset = None
    pages = 0
    while True:
        try:
            points, next_offset = scroll_collection(limit=250, offset=offset, hours=lookback_hours)
            all_points.extend(points)
            pages += 1
            if not next_offset or pages > 20:
                break
            offset = next_offset
        except Exception as e:
            log.error(f"Qdrant scroll error: {e}")
            stats["errors"] += 1
            break
    
    stats["scanned"] = len(all_points)
    log.info(f"Loaded {len(all_points)} recent entries for audit")
    
    # Pass 1: Hard reject + TTL decay
    to_llm_score = []
    for point in all_points:
        pid = point["id"]
        text = point["payload"].get("text", "")
        source = point["payload"].get("source", "")
        ts_ms = point["payload"].get("timestamp", 0)
        
        reason = is_hard_reject(text)
        if not reason:
            reason = is_ttl_expired(text, ts_ms)
            if reason:
                stats["ttl_expired"] += 1
        else:
            stats["hard_rejected"] += 1
        
        if reason:
            label = "ttl_expired" if reason.startswith("ttl") else "hard_reject"
            if verbose:
                log.info(f"{label.upper()} [{reason}]: {text[:80]}")
            log_decision(pid, text, source, "soft-delete" if not dry_run else "dry-run-delete", reason)
            if not dry_run:
                try:
                    soft_delete(pid)
                except Exception as e:
                    log.error(f"Failed to soft-delete {pid}: {e}")
                    stats["errors"] += 1
        else:
            # Tag behavioral/relational entries — they're protected from LLM scoring
            behavioral = is_behavioral_knowledge(text)
            to_llm_score.append({"id": pid, "text": text, "source": source, "protected": behavioral})
    
    # Separate protected entries before LLM scoring
    protected = [e for e in to_llm_score if e.get("protected")]
    to_score = [e for e in to_llm_score if not e.get("protected")]
    
    for entry in protected:
        stats["kept"] += 1
        stats["behavioral_protected"] += 1
        if verbose:
            log.info(f"PROTECTED [behavioral]: {entry['text'][:80]}")
        log_decision(entry["id"], entry["text"], entry["source"], "keep", "behavioral_protected")
    
    log.info(f"Hard reject: {stats['hard_rejected']}, TTL expired: {stats['ttl_expired']}, Protected: {len(protected)}. Sending {len(to_score)} to LLM scoring.")
    
    # Pass 2: LLM scoring (if enabled and within batch limit)
    to_llm_score = to_score
    if not skip_llm and to_llm_score:
        batch = to_llm_score[:LLM_MAX_BATCH]
        if len(to_llm_score) > LLM_MAX_BATCH:
            log.warning(f"LLM batch capped at {LLM_MAX_BATCH} (have {len(to_llm_score)}); remainder kept")
        
        scores = llm_score_batch(batch)
        log.info(f"LLM scored {len(scores)} entries")
        
        for entry in batch:
            pid = entry["id"]
            text = entry["text"]
            source = entry["source"]
            score = scores.get(pid)
            
            if score is None:
                # Scoring failed for this entry — keep it (safe default)
                stats["kept"] += 1
                log_decision(pid, text, source, "keep", "llm_score_missing", score)
                continue
            
            if score < LLM_REJECT_BELOW:
                stats["llm_rejected"] += 1
                if verbose:
                    log.info(f"LLM REJECT (score={score:.1f}): {text[:80]}")
                log_decision(pid, text, source, "soft-delete" if not dry_run else "dry-run-delete", "llm_low_score", score)
                if not dry_run:
                    try:
                        soft_delete(pid)
                    except Exception as e:
                        log.error(f"Failed to soft-delete {pid}: {e}")
                        stats["errors"] += 1
            else:
                stats["kept"] += 1
                if verbose and score < 6:
                    log.info(f"LLM KEEP (score={score:.1f}): {text[:80]}")
                log_decision(pid, text, source, "keep", "llm_score", score)
        
        # Entries beyond LLM_MAX_BATCH: keep
        for entry in to_llm_score[LLM_MAX_BATCH:]:
            stats["kept"] += 1
    else:
        stats["kept"] += len(to_llm_score)
    
    log.info(
        f"Audit complete — scanned={stats['scanned']} "
        f"hard_rejected={stats['hard_rejected']} "
        f"llm_rejected={stats['llm_rejected']} "
        f"kept={stats['kept']} "
        f"errors={stats['errors']}"
    )
    return stats


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Engram Quality Gate — audit and clean Qdrant memories")
    parser.add_argument("--dry-run", action="store_true", help="Log decisions without soft-deleting")
    parser.add_argument("--skip-llm", action="store_true", help="Only apply hard-reject patterns (no LLM scoring)")
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK_HOURS, help="Hours to look back (default: 48)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print each decision")
    args = parser.parse_args()
    
    stats = run_audit(
        lookback_hours=args.lookback,
        dry_run=args.dry_run,
        skip_llm=args.skip_llm,
        verbose=args.verbose,
    )
    
    # Summary output (for cron job capture)
    deleted = stats["hard_rejected"] + stats["ttl_expired"] + stats["llm_rejected"]
    if deleted > 0:
        print(
            f"Quality gate: removed {deleted} memories — "
            f"{stats['hard_rejected']} pattern, {stats['ttl_expired']} TTL-expired, "
            f"{stats['llm_rejected']} LLM — from {stats['scanned']} scanned."
        )
    else:
        print(f"Quality gate: {stats['scanned']} memories scanned, all clean.")
