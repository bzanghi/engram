#!/usr/bin/env python3
"""
Engram Memory Consolidator
===========================
Finds semantically near-duplicate memories in Qdrant and merges them.
"Merge" = keep the most informative version, soft-delete the rest.

Algorithm:
  1. Scroll recent auto-capture entries
  2. For each entry, run a Qdrant vector similarity search
  3. If a near-duplicate (score > DEDUP_THRESHOLD) exists that was also auto-captured:
     - Compare specificity (longer + richer = better)
     - Keep the better one; soft-delete the rest
  4. Log all decisions

Runs every 4 hours via cron (offset from quality-gate which runs every 2h).
Can be run manually: python3 consolidate.py [--dry-run] [--lookback N]
"""

import json
import re
import sys
import time
import datetime
import argparse
import logging
from pathlib import Path
from typing import Optional

import requests

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
QDRANT_URL = "http://localhost:6333"
COLLECTION = "engram"
OLLAMA_URL = "http://127.0.0.1:11434"
EMBED_MODEL = "nomic-embed-text:latest"

# Similarity threshold above which two entries are considered near-duplicates
# (Engram's own dedupeThreshold is 0.8; we use 0.82 to catch what it misses)
DEDUP_THRESHOLD = 0.82

# Sources eligible for dedup (skip manual entries — those are intentional)
DEDUP_SOURCES = {"auto-capture", "omi_pendant", "omi_pendant_diarized", "whisper_proxy_realtime"}

# Only look at entries newer than this many hours
DEFAULT_LOOKBACK_HOURS = 96

LOG_PATH = Path(os.environ.get("ENGRAM_LOG_DIR", str(Path.home() / ".engram" / "logs"))) / "consolidate.jsonl"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("consolidate")


# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
def log_decision(action: str, kept_id: str, kept_text: str, deleted_ids: list[str],
                 deleted_texts: list[str], score: float):
    record = {
        "ts": datetime.datetime.now().isoformat(),
        "action": action,
        "kept_id": kept_id,
        "kept_text": kept_text[:120],
        "deleted_ids": deleted_ids,
        "deleted_texts": [t[:80] for t in deleted_texts],
        "similarity_score": round(score, 4),
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Qdrant helpers
# ──────────────────────────────────────────────────────────────────────────────
def get_recent_points(lookback_hours: int) -> list[dict]:
    """Scroll recent non-forgotten auto-capture points."""
    cutoff_ms = int((time.time() - lookback_hours * 3600) * 1000)
    all_points = []
    offset = None
    
    while True:
        body = {
            "limit": 250,
            "with_payload": True,
            "with_vector": True,
            "filter": {
                "must": [{"key": "forgotten", "match": {"value": False}}],
                "should": [{"key": "source", "match": {"value": s}} for s in DEDUP_SOURCES],
            },
        }
        if offset:
            body["offset"] = offset
        
        resp = requests.post(
            f"{QDRANT_URL}/collections/{COLLECTION}/points/scroll",
            json=body, timeout=15,
        )
        resp.raise_for_status()
        result = resp.json().get("result", {})
        points = result.get("points", [])
        
        # Filter by timestamp
        recent = [p for p in points if p["payload"].get("timestamp", 0) >= cutoff_ms]
        all_points.extend(recent)
        
        next_offset = result.get("next_page_offset")
        if not next_offset or len(recent) < len(points):
            # Stop if we've hit old entries or no more pages
            break
        offset = next_offset
    
    return all_points


def search_similar(point_id: str, vector: list[float], top_k: int = 5) -> list[dict]:
    """Find similar points via vector search, excluding the source point itself."""
    resp = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/search",
        json={
            "vector": vector,
            "limit": top_k + 1,  # +1 because the point itself will appear
            "with_payload": True,
            "with_vector": False,
            "filter": {
                "must": [{"key": "forgotten", "match": {"value": False}}],
                "should": [{"key": "source", "match": {"value": s}} for s in DEDUP_SOURCES],
            },
        },
        timeout=10,
    )
    resp.raise_for_status()
    results = resp.json().get("result", [])
    # Exclude the source point
    return [r for r in results if r["id"] != point_id]


def soft_delete(entry_id: str):
    resp = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/payload",
        json={"payload": {"forgotten": True}, "points": [entry_id]},
        timeout=10,
    )
    resp.raise_for_status()


# ──────────────────────────────────────────────────────────────────────────────
# Specificity scoring (heuristic — no LLM needed)
# ──────────────────────────────────────────────────────────────────────────────
def specificity_score(text: str) -> float:
    """
    Score a memory text for information density (0-1).
    Higher = more specific = more likely to be the canonical version.
    """
    text = text.strip()
    score = 0.0
    
    # Length signal (longer = usually more complete)
    score += min(len(text) / 200.0, 1.0) * 0.35
    
    # Contains numbers/quantities (concrete facts)
    num_numbers = len(re.findall(r'\b\d+[.,]?\d*\b', text))
    score += min(num_numbers / 3.0, 1.0) * 0.20
    
    # Contains proper nouns / capitalized words (named entities)
    num_caps = len(re.findall(r'\b[A-Z][a-z]+\b', text))
    score += min(num_caps / 4.0, 1.0) * 0.15
    
    # Contains punctuation variety (more structured)
    has_colon = ':' in text
    has_paren = '(' in text
    score += (0.05 if has_colon else 0) + (0.05 if has_paren else 0)
    
    # Penalize very short entries
    if len(text) < 30:
        score *= 0.5
    
    # Penalize generic patterns
    generic_pats = [r'\bwas (implemented|completed|done|updated)\b', r'^(a |the )?\w+ (is|was) (running|active|online)']
    if any(re.search(p, text, re.IGNORECASE) for p in generic_pats):
        score *= 0.6
    
    return round(score, 3)


# Process language — the sound of not-knowing-yet
PROCESS_PATTERNS = re.compile(
    r"\b(trying|blocked|blocking|failing|failed|can't|cannot|issue|bug|broken|need to|"
    r"unclear|unknown|not yet|pending|investigating|figuring out|attempted|struggled?)\b",
    re.IGNORECASE
)
# Resolution language — the sound of having figured it out
RESOLUTION_PATTERNS = re.compile(
    r"\b(fixed|solved|working|completed|confirmed|done|resolved|deployed|succeeded|"
    r"correct|verified|now works?|properly|successfully)\b",
    re.IGNORECASE
)

# Minimum time gap (hours) between entries to flag as a temporal arc
ARC_TIME_GAP_HOURS = 2


def detect_arc(entries: list[dict]) -> dict[str, dict] | None:
    """
    Detect if a cluster contains a temporal arc: an older 'discovery' entry
    and a newer 'resolution' entry about the same thing.
    Returns {discovery: entry, resolution: entry} if found, else None.
    """
    if len(entries) < 2:
        return None

    # Sort by timestamp
    sorted_entries = sorted(entries, key=lambda e: e["payload"].get("timestamp", 0))
    oldest = sorted_entries[0]
    newest = sorted_entries[-1]

    ts_old = oldest["payload"].get("timestamp", 0)
    ts_new = newest["payload"].get("timestamp", 0)
    gap_hours = (ts_new - ts_old) / (1000 * 3600)

    if gap_hours < ARC_TIME_GAP_HOURS:
        return None

    text_old = oldest["payload"].get("text", "")
    text_new = newest["payload"].get("text", "")

    has_process = bool(PROCESS_PATTERNS.search(text_old))
    has_resolution = bool(RESOLUTION_PATTERNS.search(text_new))

    if has_process and has_resolution:
        return {"discovery": oldest, "resolution": newest, "gap_hours": gap_hours}
    return None


def enrich_with_arc(winner_id: str, discovery_text: str, gap_hours: float):
    """Add discovery_context to winner's Qdrant payload."""
    resp = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/payload",
        json={
            "payload": {
                "discovery_context": discovery_text[:200],
                "arc_gap_hours": round(gap_hours, 1),
            },
            "points": [winner_id],
        },
        timeout=10,
    )
    resp.raise_for_status()


def pick_winner(entries: list[dict]) -> tuple[dict, list[dict], dict | None]:
    """
    Given a group of near-duplicate entries, pick the best one to keep.
    Returns (winner, losers, arc_info).
    arc_info is non-None if an arc was detected — discovery context should be preserved.
    """
    arc = detect_arc(entries)

    if arc:
        # In an arc: resolution wins, but we preserve discovery context
        winner = arc["resolution"]
        losers = [e for e in entries if e["id"] != winner["id"]]
        return winner, losers, arc

    scored = [(e, specificity_score(e["payload"].get("text", ""))) for e in entries]
    scored.sort(key=lambda x: x[1], reverse=True)
    winner = scored[0][0]
    losers = [e for e, _ in scored[1:]]
    return winner, losers, None


# ──────────────────────────────────────────────────────────────────────────────
# Main consolidation loop
# ──────────────────────────────────────────────────────────────────────────────
def run_consolidation(
    lookback_hours: int = DEFAULT_LOOKBACK_HOURS,
    dry_run: bool = False,
    verbose: bool = False,
) -> dict:
    stats = {"scanned": 0, "clusters_found": 0, "merged": 0, "arcs_preserved": 0, "kept": 0, "errors": 0}
    log.info(f"Starting consolidation (lookback={lookback_hours}h, dry_run={dry_run})")
    
    try:
        points = get_recent_points(lookback_hours)
    except Exception as e:
        log.error(f"Failed to fetch points: {e}")
        stats["errors"] += 1
        return stats
    
    stats["scanned"] = len(points)
    log.info(f"Loaded {len(points)} recent entries")
    
    if not points:
        return stats
    
    # Track which IDs have already been processed (to avoid re-examining losers)
    processed_ids: set[str] = set()
    
    for point in points:
        pid = point["id"]
        if pid in processed_ids:
            continue
        
        vector = point.get("vector")
        if not vector:
            # No vector stored — skip (shouldn't happen but be safe)
            continue
        
        text = point["payload"].get("text", "")
        
        try:
            similar = search_similar(pid, vector, top_k=5)
        except Exception as e:
            log.warning(f"Search failed for {pid}: {e}")
            stats["errors"] += 1
            continue
        
        # Find near-duplicates above threshold
        dupes = [s for s in similar if s["score"] >= DEDUP_THRESHOLD]
        
        if not dupes:
            stats["kept"] += 1
            continue
        
        # Build cluster: this point + all near-duplicates (that haven't been processed)
        cluster = [point] + [
            {"id": s["id"], "payload": s["payload"], "vector": None}
            for s in dupes
            if s["id"] not in processed_ids
        ]
        
        if len(cluster) < 2:
            stats["kept"] += 1
            continue
        
        # Pick the best entry to keep
        winner, losers, arc = pick_winner(cluster)
        winner_text = winner["payload"].get("text", "")
        loser_texts = [l["payload"].get("text", "") for l in losers]
        loser_ids = [l["id"] for l in losers]
        
        stats["clusters_found"] += 1
        stats["merged"] += len(losers)
        
        # top_score: highest similarity between any two members of the cluster
        cluster_ids = {e["id"] for e in cluster}
        top_score = max(
            (s["score"] for s in similar if s["id"] in cluster_ids),
            default=DEDUP_THRESHOLD,
        )
        
        if arc:
            stats["arcs_preserved"] += 1

        arc_note = ""
        if arc:
            gap = arc.get("gap_hours", 0)
            arc_note = f" [ARC: {gap:.1f}h gap, discovery context preserved]"
        
        if verbose:
            log.info(f"CLUSTER (score={top_score:.3f}){arc_note}:")
            log.info(f"  KEEP: {winner_text[:90]}")
            for lt in loser_texts:
                prefix = "ARC-SRC" if arc and lt == arc["discovery"]["payload"].get("text", "") else "DROP"
                log.info(f"  {prefix}: {lt[:90]}")
        
        log_decision(
            action="soft-delete" if not dry_run else "dry-run",
            kept_id=winner["id"],
            kept_text=winner_text,
            deleted_ids=loser_ids,
            deleted_texts=loser_texts,
            score=top_score,
        )
        
        if not dry_run:
            # If this is a temporal arc, enrich the winner with discovery context
            if arc:
                try:
                    enrich_with_arc(
                        winner["id"],
                        arc["discovery"]["payload"].get("text", ""),
                        arc.get("gap_hours", 0),
                    )
                except Exception as e:
                    log.warning(f"Failed to enrich arc winner {winner['id']}: {e}")
            
            for loser in losers:
                try:
                    soft_delete(loser["id"])
                except Exception as e:
                    log.error(f"Failed to soft-delete {loser['id']}: {e}")
                    stats["errors"] += 1
        
        # Mark all cluster members as processed
        for entry in cluster:
            processed_ids.add(entry["id"])
    
    log.info(
        f"Consolidation complete — scanned={stats['scanned']} "
        f"clusters={stats['clusters_found']} merged={stats['merged']} "
        f"arcs_preserved={stats['arcs_preserved']} "
        f"kept={stats['kept']} errors={stats['errors']}"
    )
    return stats


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Engram consolidator — merge near-duplicate memories")
    parser.add_argument("--dry-run", action="store_true", help="Log without deleting")
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK_HOURS, help="Hours to look back")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print each cluster")
    args = parser.parse_args()
    
    stats = run_consolidation(
        lookback_hours=args.lookback,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )
    
    merged = stats["merged"]
    clusters = stats["clusters_found"]
    arcs = stats["arcs_preserved"]
    if merged > 0:
        arc_note = f", {arcs} temporal arcs preserved" if arcs else ""
        print(f"Consolidation: collapsed {clusters} clusters, removed {merged} duplicates{arc_note} from {stats['scanned']} scanned.")
    else:
        print(f"Consolidation: {stats['scanned']} memories scanned, no near-duplicates found.")
