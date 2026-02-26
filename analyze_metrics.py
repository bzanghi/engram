#!/usr/bin/env python3
"""
Engram Metrics Analyzer
Collects pendant transcription quality metrics and memory relevance scores.
"""

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import requests

# Paths
WORKSPACE = Path(os.environ.get("ENGRAM_WORKSPACE", str(Path.home() / ".engram")))
PENDANT_RECORDINGS = WORKSPACE / "tools" / "omi-bridge" / "memory" / "omi-memories.jsonl"
PENDANT_PROCESSED = WORKSPACE / "tools" / "omi-bridge" / "memory" / "omi-memories-processed.jsonl"
ANALYSIS_DIR = WORKSPACE / "memory" / "engram-analysis"
QDRANT_URL = "http://localhost:6333"
QDRANT_COLLECTION = "engram"


def query_qdrant_memories(days=1):
    """Get memories from last N days."""
    try:
        cutoff_ts = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
        
        response = requests.post(
            f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points/scroll",
            json={
                "filter": {
                    "must": [
                        {"key": "timestamp", "range": {"gte": cutoff_ts}}
                    ]
                },
                "limit": 1000,
                "with_payload": True
            }
        )
        
        if response.status_code == 200:
            data = response.json()
            return data.get("result", {}).get("points", [])
        return []
    except Exception as e:
        print(f"Error querying Qdrant: {e}")
        return []


def analyze_pendant_recordings(days=1):
    """Analyze pendant recording success rates."""
    stats = {
        "total": 0,
        "successful": 0,
        "failed": 0,
        "avg_confidence": 0.0,
        "error_patterns": []
    }
    
    # Count processed recordings (successful)
    if PENDANT_PROCESSED.exists():
        with open(PENDANT_PROCESSED) as f:
            for line in f:
                if line.strip():
                    stats["total"] += 1
                    stats["successful"] += 1
    
    # Count pending/failed (if queue has old items)
    if PENDANT_RECORDINGS.exists():
        with open(PENDANT_RECORDINGS) as f:
            for line in f:
                if line.strip():
                    stats["total"] += 1
                    stats["failed"] += 1
    
    return stats


def generate_report(date_str=None):
    """Generate daily metrics report."""
    if date_str is None:
        date_str = datetime.now().strftime("%Y-%m-%d")
    
    pendant_stats = analyze_pendant_recordings(days=1)
    qdrant_memories = query_qdrant_memories(days=1)
    
    # Calculate success rate
    total = pendant_stats["total"]
    success_rate = (pendant_stats["successful"] / total * 100) if total > 0 else 0
    
    report = f"""# Engram Metrics — {date_str}

## Pendant Recordings
- **Total:** {pendant_stats["total"]}
- **Successful:** {pendant_stats["successful"]} ({success_rate:.1f}%)
- **Failed/Garbled:** {pendant_stats["failed"]} ({100-success_rate:.1f}%)

## Memory Storage (Qdrant)
- **New memories today:** {len(qdrant_memories)}
- **Sources:** {_count_sources(qdrant_memories)}

## Patterns Detected
{_detect_patterns(pendant_stats, qdrant_memories)}

## Notes
- Analysis run: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- Qdrant collection: {QDRANT_COLLECTION}
- Pendant queue: {PENDANT_RECORDINGS}
"""
    
    # Write report
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = ANALYSIS_DIR / f"{date_str}.md"
    report_path.write_text(report)
    
    return report_path


def _count_sources(memories):
    """Count memory sources."""
    sources = {}
    for mem in memories:
        source = mem.get("payload", {}).get("source", "unknown")
        sources[source] = sources.get(source, 0) + 1
    return ", ".join([f"{k}: {v}" for k, v in sources.items()]) or "none"


def _detect_patterns(pendant_stats, qdrant_memories):
    """Detect quality patterns."""
    patterns = []
    
    # Low success rate
    if pendant_stats["total"] > 0:
        success_rate = pendant_stats["successful"] / pendant_stats["total"]
        if success_rate < 0.5:
            patterns.append(f"- ⚠️ Low success rate ({success_rate*100:.1f}%) — investigate failures")
    
    # No recordings
    if pendant_stats["total"] == 0:
        patterns.append("- No pendant recordings today")
    
    # Memory capture issues
    if len(qdrant_memories) == 0 and pendant_stats["successful"] > 0:
        patterns.append("- ⚠️ Recordings succeeded but no memories captured — check Engram pipeline")
    
    return "\n".join(patterns) if patterns else "- No significant patterns detected"


if __name__ == "__main__":
    report_path = generate_report()
    print(f"Report generated: {report_path}")
    print(f"\nSummary:")
    print(report_path.read_text())
