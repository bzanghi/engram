import os

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text:latest")


def embed_text(text: str) -> list[float]:
    """Generate a 768-dim embedding vector for text using Ollama."""
    response = requests.post(
        f"{OLLAMA_URL}/v1/embeddings",
        json={"model": EMBED_MODEL, "input": text},
        timeout=30,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Ollama embedding failed ({response.status_code}): {response.text}")

    data = response.json()
    return data["data"][0]["embedding"]
