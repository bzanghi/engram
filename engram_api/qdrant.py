import requests


class QdrantClient:
    """Minimal Qdrant REST client. No SDK dependency — consistent with existing Engram scripts."""

    def __init__(self, url: str, collection: str):
        self.url = url.rstrip("/")
        self.collection = collection

    def _base(self) -> str:
        return f"{self.url}/collections/{self.collection}/points"

    def search(self, vector: list[float], limit: int = 5) -> list[dict]:
        """Vector similarity search, excluding forgotten points."""
        response = requests.post(
            f"{self._base()}/search",
            json={
                "vector": vector,
                "limit": limit,
                "with_payload": True,
                "filter": {
                    "must": [
                        {"key": "forgotten", "match": {"value": False}}
                    ]
                },
            },
            timeout=10,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Qdrant search failed ({response.status_code}): {response.text}")
        return response.json()["result"]

    def upsert(self, point_id: str, vector: list[float], payload: dict) -> bool:
        """Insert or update a point."""
        response = requests.put(
            self._base(),
            json={
                "points": [
                    {"id": point_id, "vector": vector, "payload": payload}
                ]
            },
            timeout=10,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Qdrant upsert failed ({response.status_code}): {response.text}")
        return True

    def soft_delete(self, point_id: str) -> bool:
        """Soft-delete a point by setting forgotten=True in payload."""
        response = requests.post(
            f"{self._base()}/payload",
            json={
                "payload": {"forgotten": True},
                "points": [point_id],
            },
            timeout=10,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Qdrant soft_delete failed ({response.status_code}): {response.text}")
        return True

    def set_payload(self, point_id: str, payload: dict) -> bool:
        """Update payload fields on a point (merge, not replace)."""
        response = requests.post(
            f"{self._base()}/payload",
            json={
                "payload": payload,
                "points": [point_id],
            },
            timeout=10,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Qdrant set_payload failed ({response.status_code}): {response.text}")
        return True

    def search_with_filter(self, vector: list[float], must_conditions: list[dict], limit: int = 10) -> list[dict]:
        """Vector similarity search with additional Qdrant filter conditions.

        Always excludes forgotten points. Pass additional must_conditions as
        Qdrant filter objects, e.g. [{"key": "lifecycle", "match": {"any": ["memory", "synthesis"]}}].
        """
        must = [{"key": "forgotten", "match": {"value": False}}] + must_conditions
        response = requests.post(
            f"{self._base()}/search",
            json={
                "vector": vector,
                "limit": limit,
                "with_payload": True,
                "filter": {"must": must},
            },
            timeout=10,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Qdrant search_with_filter failed ({response.status_code}): {response.text}")
        return response.json()["result"]

    def get_by_ids(self, ids: list[str]) -> list[dict]:
        """Fetch specific points by ID. Returns list of point dicts with payload. Does not filter by forgotten — callers are responsible for lifecycle awareness."""
        response = requests.post(
            self._base(),
            json={"ids": ids, "with_payload": True},
            timeout=10,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Qdrant get_by_ids failed ({response.status_code}): {response.text}")
        return response.json()["result"]

    def scroll_with_filter(self, must_conditions: list[dict], limit: int = 50) -> list[dict]:
        """Filter-only paginated scan (no vector). Excludes forgotten points.

        Uses Qdrant's /points/scroll endpoint. Returns at most `limit` points; for
        larger result sets, callers should paginate via offset (not exposed in v0).
        """
        must = [{"key": "forgotten", "match": {"value": False}}] + must_conditions
        response = requests.post(
            f"{self.url}/collections/{self.collection}/points/scroll",
            json={
                "limit": limit,
                "with_payload": True,
                "filter": {"must": must},
            },
            timeout=10,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Qdrant scroll_with_filter failed ({response.status_code}): {response.text}")
        return response.json()["result"]["points"]

    def scroll_page(self, must_conditions: list[dict], offset=None, limit: int = 200) -> dict:
        """Filter-only paginated scan with cursor support. Excludes forgotten points.

        Returns {"points": [...], "next_offset": <opaque cursor or None>}.
        Pass next_offset back as `offset` on subsequent calls until it returns None.
        Used by long-running backfill/migration scripts. For one-shot bounded
        listings, prefer scroll_with_filter (which discards the cursor).
        """
        must = [{"key": "forgotten", "match": {"value": False}}] + must_conditions
        body = {
            "limit": limit,
            "with_payload": True,
            "filter": {"must": must},
        }
        if offset is not None:
            body["offset"] = offset
        response = requests.post(
            f"{self.url}/collections/{self.collection}/points/scroll",
            json=body,
            timeout=10,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Qdrant scroll_page failed ({response.status_code}): {response.text}")
        result = response.json()["result"]
        return {"points": result["points"], "next_offset": result.get("next_page_offset")}
