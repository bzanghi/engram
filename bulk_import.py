#!/usr/bin/env python3
"""
Engram Bulk Import — Seed Qdrant with existing memory/markdown files.

Reads markdown files, chunks them at paragraph boundaries (~500 chars),
filters out sensitive/trivial content, embeds via Ollama nomic-embed-text,
deduplicates against existing Qdrant points, and inserts new memories.
"""

import glob
import json
import os
import re
import time
import uuid
import urllib.request
from pathlib import Path

# --- Configuration ---
WORKSPACE = os.environ.get("ENGRAM_WORKSPACE", str(Path.home() / ".engram"))
OLLAMA_URL = "http://127.0.0.1:11434/v1/embeddings"
QDRANT_URL = "http://localhost:6333"
COLLECTION = "engram"
EMBED_MODEL = "nomic-embed-text:latest"
DUPLICATE_THRESHOLD = 0.85
CHUNK_TARGET = 500  # target chunk size in characters
EMBED_BATCH_SIZE = 20  # how many texts to embed at once

# Files with high importance (identity/core files)
HIGH_IMPORTANCE_FILES = {
    "MEMORY.md", "SOUL.md", "CONSTITUTION.md", "USER.md", "IDENTITY.md",
    "preferences.md", "home.md", "work.md", "projects.md", "people.md", "lessons.md"
}

# Sensitive patterns to skip
SENSITIVE_PATTERNS = [
    r'(?i)(api[_-]?key|token|password|secret|credential)',
    r'(?i)(sk-[a-zA-Z0-9]+)',
    r'(?i)(ghp_[a-zA-Z0-9]+)',
    r'(?i)(xoxb-[a-zA-Z0-9]+)',
    r'(?i)(8f0ed8c3)',  # Govee API key prefix
    r'(?i)(ELEVENLABS_API_KEY)',
    r'(?i)(OAuth|PKCE|Client ID:\s*\w+)',
    r'(?i)(stored in.*script.*8f)',
    r'(?i)(\b[A-Za-z0-9+/]{40,}\b)',  # long base64-like strings (potential keys)
]

# Patterns indicating code-only blocks (no useful semantic content)
CODE_BLOCK_PATTERN = re.compile(r'^```[\s\S]*?```$', re.MULTILINE)


def http_post(url: str, data: dict, timeout: int = 30) -> dict:
    """POST JSON to a URL and return parsed response."""
    body = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_put(url: str, data: dict, timeout: int = 30) -> dict:
    """PUT JSON to a URL and return parsed response."""
    body = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="PUT"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def is_sensitive(text: str) -> bool:
    """Check if a chunk contains sensitive information."""
    for pattern in SENSITIVE_PATTERNS:
        if re.search(pattern, text):
            return True
    return False


def is_trivial(text: str) -> bool:
    """Check if a chunk is trivial (only formatting, headers, or too short)."""
    stripped = text.strip()

    # Too short
    if len(stripped) < 30:
        return True

    # Only headers and/or horizontal rules
    lines = [l.strip() for l in stripped.split("\n") if l.strip()]
    if all(l.startswith("#") or l == "---" or l == "***" or l == "___" for l in lines):
        return True

    # Only table headers (lines with only |, -, and spaces)
    if all(re.match(r'^[\|\-\s:]+$', l) for l in lines):
        return True

    # Only a table with just formatting (header + separator, no data)
    if len(lines) <= 2 and all("|" in l for l in lines):
        return True

    return False


def is_code_only(text: str) -> bool:
    """Check if a chunk is only a code block with command examples."""
    stripped = text.strip()
    # If the chunk is entirely a code block
    if stripped.startswith("```") and stripped.endswith("```"):
        # Check if it's just commands (lines starting with common command patterns)
        inner = stripped[3:].split("\n", 1)
        if len(inner) > 1:
            code = inner[1].rsplit("```", 1)[0]
            lines = [l.strip() for l in code.split("\n") if l.strip()]
            command_patterns = [
                r'^(python3?|pip|npm|curl|cd|source|export|adb|sonos|openhue|ollama|gcalcli|openclaw)\s',
                r'^\$\s',
                r'^#\s',  # comments
            ]
            if lines and all(
                any(re.match(p, l) for p in command_patterns) or l.startswith("#")
                for l in lines
            ):
                return True
    return False


def chunk_text(text: str, target_size: int = CHUNK_TARGET) -> list[str]:
    """Split text into chunks at paragraph boundaries (double newline)."""
    # Split on double newlines (paragraph boundaries)
    paragraphs = re.split(r'\n\n+', text)

    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # If adding this paragraph would exceed target and we have content, flush
        if current and len(current) + len(para) + 2 > target_size * 1.5:
            chunks.append(current.strip())
            current = para
        else:
            if current:
                current += "\n\n" + para
            else:
                current = para

        # If current chunk is already way over target, flush it
        if len(current) > target_size * 2:
            chunks.append(current.strip())
            current = ""

    if current.strip():
        chunks.append(current.strip())

    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts using Ollama nomic-embed-text. Returns list of vectors."""
    # Ollama v1/embeddings supports single input; batch by calling multiple times
    # Actually the OpenAI-compatible endpoint supports input as array
    data = {
        "model": EMBED_MODEL,
        "input": texts
    }
    result = http_post(OLLAMA_URL, data, timeout=60)
    return [item["embedding"] for item in result["data"]]


def check_duplicate(vector: list[float]) -> bool:
    """Check if a similar vector already exists in Qdrant (above threshold)."""
    data = {
        "vector": vector,
        "limit": 1,
        "score_threshold": DUPLICATE_THRESHOLD,
        "with_payload": False
    }
    result = http_post(f"{QDRANT_URL}/collections/{COLLECTION}/points/search", data)
    return len(result.get("result", [])) > 0


def store_point(point_id: str, vector: list[float], text: str, importance: float) -> dict:
    """Store a point in Qdrant."""
    now_ms = int(time.time() * 1000)
    data = {
        "points": [
            {
                "id": point_id,
                "vector": vector,
                "payload": {
                    "text": text,
                    "source": "bulk-import",
                    "timestamp": now_ms,
                    "session_key": "bootstrap",
                    "entities": [],
                    "importance": importance,
                    "access_count": 0,
                    "last_accessed": 0,
                    "forgotten": False
                }
            }
        ]
    }
    return http_put(f"{QDRANT_URL}/collections/{COLLECTION}/points", data)


def get_importance(filepath: str) -> float:
    """Determine importance based on file name."""
    basename = os.path.basename(filepath)
    if basename in HIGH_IMPORTANCE_FILES:
        return 0.8
    return 0.6


def collect_files() -> list[str]:
    """Collect all target markdown files."""
    files = []

    # Core identity files
    for name in ["MEMORY.md", "SOUL.md", "CONSTITUTION.md", "USER.md", "IDENTITY.md", "TOOLS.md"]:
        path = os.path.join(WORKSPACE, name)
        if os.path.exists(path):
            files.append(path)

    # All memory/*.md files (recursive)
    for f in sorted(glob.glob(os.path.join(WORKSPACE, "memory", "**", "*.md"), recursive=True)):
        files.append(f)

    return files


def filter_tools_md(text: str) -> str:
    """For TOOLS.md, remove sections with sensitive data (API keys, passwords, credentials)."""
    # Remove entire sections that contain sensitive info
    # Split by ## headers and filter out sensitive sections
    sections = re.split(r'(?=^## )', text, flags=re.MULTILINE)
    safe_sections = []

    sensitive_section_keywords = [
        'API Key', 'OAuth', 'Token File', 'Password', 'Credentials',
        'API_KEY', 'Client ID', 'stored in script',
    ]

    for section in sections:
        # Check if section header or content contains sensitive keywords
        skip = False
        for kw in sensitive_section_keywords:
            if kw.lower() in section.lower():
                skip = True
                break

        # Also check for actual key patterns
        if re.search(r'8f0ed8c3|sk-|ghp_|xoxb-', section):
            skip = True

        if not skip:
            safe_sections.append(section)

    return "\n\n".join(safe_sections)


def main():
    print("=" * 60)
    print("ENGRAM BULK IMPORT")
    print("=" * 60)
    print()

    # Collect files
    files = collect_files()
    print(f"Found {len(files)} files to process")
    print()

    # Stats
    total_chunks = 0
    total_stored = 0
    total_duplicates = 0
    total_skipped_sensitive = 0
    total_skipped_trivial = 0
    total_errors = 0
    files_processed = 0

    for filepath in files:
        basename = os.path.basename(filepath)
        rel_path = os.path.relpath(filepath, WORKSPACE)
        importance = get_importance(filepath)

        print(f"\n--- Processing: {rel_path} (importance={importance}) ---")

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            print(f"  ERROR reading file: {e}")
            total_errors += 1
            continue

        # Special handling for TOOLS.md — filter sensitive sections
        if basename == "TOOLS.md":
            text = filter_tools_md(text)

        # Chunk the text
        chunks = chunk_text(text)
        valid_chunks = []

        for chunk in chunks:
            if is_trivial(chunk):
                total_skipped_trivial += 1
                continue
            if is_sensitive(chunk):
                total_skipped_sensitive += 1
                continue
            if is_code_only(chunk):
                total_skipped_trivial += 1
                continue
            valid_chunks.append(chunk)

        total_chunks += len(valid_chunks)
        print(f"  {len(chunks)} raw chunks → {len(valid_chunks)} valid (skipped: {len(chunks) - len(valid_chunks)} trivial/sensitive)")

        if not valid_chunks:
            files_processed += 1
            continue

        # Embed in batches
        for batch_start in range(0, len(valid_chunks), EMBED_BATCH_SIZE):
            batch = valid_chunks[batch_start:batch_start + EMBED_BATCH_SIZE]

            try:
                vectors = embed_texts(batch)
            except Exception as e:
                print(f"  ERROR embedding batch: {e}")
                total_errors += len(batch)
                continue

            for i, (chunk, vector) in enumerate(zip(batch, vectors)):
                idx = batch_start + i
                try:
                    # Check for duplicates
                    if check_duplicate(vector):
                        total_duplicates += 1
                        continue

                    # Store
                    point_id = str(uuid.uuid4())
                    store_point(point_id, vector, chunk, importance)
                    total_stored += 1

                except Exception as e:
                    print(f"  ERROR on chunk {idx}: {e}")
                    total_errors += 1

                # Progress report
                global_idx = total_stored + total_duplicates + total_errors
                if global_idx > 0 and global_idx % 10 == 0:
                    print(f"  [progress] stored={total_stored}, duplicates={total_duplicates}, errors={total_errors}")

        files_processed += 1

    # Final Qdrant count
    try:
        req = urllib.request.Request(f"{QDRANT_URL}/collections/{COLLECTION}")
        with urllib.request.urlopen(req, timeout=10) as resp:
            info = json.loads(resp.read().decode("utf-8"))
            final_count = info["result"]["points_count"]
    except Exception:
        final_count = "unknown"

    print()
    print("=" * 60)
    print("BULK IMPORT COMPLETE")
    print("=" * 60)
    print(f"  Files processed:      {files_processed}")
    print(f"  Total valid chunks:   {total_chunks}")
    print(f"  Stored (new):         {total_stored}")
    print(f"  Duplicates skipped:   {total_duplicates}")
    print(f"  Skipped (sensitive):  {total_skipped_sensitive}")
    print(f"  Skipped (trivial):    {total_skipped_trivial}")
    print(f"  Errors:               {total_errors}")
    print(f"  Total Qdrant points:  {final_count}")
    print("=" * 60)


if __name__ == "__main__":
    main()
