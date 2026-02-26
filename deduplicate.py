#!/usr/bin/env python3
"""Find and optionally remove near-duplicate memories in Qdrant engram collection.

Usage:
    python3 deduplicate.py              # Dry run - show duplicates
    python3 deduplicate.py --delete     # Actually remove duplicates (keeps newest)
"""

import sys
import json
import urllib.request
from collections import defaultdict

QDRANT_URL = "http://localhost:6333"
COLLECTION = "engram"
SIMILARITY_THRESHOLD = 0.97  # Very high - only near-exact duplicates


def get_all_points(limit=100, offset=None):
    """Scroll through all points."""
    body = {"limit": limit, "with_payload": True, "with_vector": False}
    if offset:
        body["offset"] = offset
    
    req = urllib.request.Request(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/scroll",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    resp = json.loads(urllib.request.urlopen(req).read())
    return resp["result"]["points"], resp["result"].get("next_page_offset")


def find_text_duplicates(points):
    """Find duplicates by exact text match."""
    text_map = defaultdict(list)
    for p in points:
        text = p["payload"].get("text", "")
        if text:
            # Normalize whitespace for comparison
            normalized = " ".join(text.split())
            text_map[normalized].append(p)
    
    duplicates = []
    for text, pts in text_map.items():
        if len(pts) > 1:
            # Sort by timestamp (keep newest)
            pts.sort(key=lambda x: x["payload"].get("timestamp", ""), reverse=True)
            keep = pts[0]
            remove = pts[1:]
            duplicates.append({
                "text": text[:100],
                "count": len(pts),
                "keep_id": keep["id"],
                "remove_ids": [p["id"] for p in remove]
            })
    
    return duplicates


def delete_points(point_ids):
    """Delete points by ID."""
    body = {"points": point_ids}
    req = urllib.request.Request(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/delete",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    resp = json.loads(urllib.request.urlopen(req).read())
    return resp


def main():
    delete = "--delete" in sys.argv
    
    print(f"Scanning {COLLECTION} collection for duplicates...")
    
    all_points = []
    offset = None
    while True:
        points, offset = get_all_points(limit=100, offset=offset)
        all_points.extend(points)
        if not offset:
            break
    
    print(f"Total points: {len(all_points)}")
    
    duplicates = find_text_duplicates(all_points)
    
    if not duplicates:
        print("No duplicates found!")
        return
    
    total_removable = sum(len(d["remove_ids"]) for d in duplicates)
    print(f"\nFound {len(duplicates)} duplicate groups ({total_removable} removable points):\n")
    
    for d in duplicates:
        print(f"  [{d['count']}x] {d['text']}...")
        print(f"       Keep: {d['keep_id']}, Remove: {d['remove_ids']}")
    
    if delete:
        all_remove = []
        for d in duplicates:
            all_remove.extend(d["remove_ids"])
        
        print(f"\nDeleting {len(all_remove)} duplicate points...")
        result = delete_points(all_remove)
        print(f"Done: {result}")
    else:
        print(f"\nDry run. Use --delete to remove {total_removable} duplicates.")


if __name__ == "__main__":
    main()
