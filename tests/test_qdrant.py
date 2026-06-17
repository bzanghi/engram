import pytest
from unittest.mock import patch, MagicMock
from engram_api.qdrant import QdrantClient


@pytest.fixture
def client():
    return QdrantClient("http://localhost:6333", "test_collection")


class TestSearchWithFilter:
    def test_returns_results_with_lifecycle_filter(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "result": [{"id": "abc", "score": 0.9, "payload": {"lifecycle": "memory"}}]
        }
        with patch("requests.post", return_value=mock_response) as mock_post:
            result = client.search_with_filter(
                vector=[0.1] * 768,
                must_conditions=[{"key": "lifecycle", "match": {"any": ["memory", "synthesis"]}}],
                limit=10,
            )
        assert len(result) == 1
        assert result[0]["id"] == "abc"
        sent = mock_post.call_args[1]["json"]
        must = sent["filter"]["must"]
        assert {"key": "forgotten", "match": {"value": False}} in must
        assert {"key": "lifecycle", "match": {"any": ["memory", "synthesis"]}} in must

    def test_empty_must_conditions_still_filters_forgotten(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"result": []}
        with patch("requests.post", return_value=mock_response) as mock_post:
            client.search_with_filter(vector=[0.1] * 768, must_conditions=[], limit=5)
        sent = mock_post.call_args[1]["json"]
        assert {"key": "forgotten", "match": {"value": False}} in sent["filter"]["must"]

    def test_raises_on_non_200(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Internal error"
        with patch("requests.post", return_value=mock_response):
            with pytest.raises(RuntimeError, match="search_with_filter failed"):
                client.search_with_filter(vector=[0.1] * 768, must_conditions=[], limit=5)


class TestGetByIds:
    def test_returns_points_for_ids(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "result": [
                {"id": "abc", "payload": {"text": "hello"}},
                {"id": "def", "payload": {"text": "world"}},
            ]
        }
        with patch("requests.post", return_value=mock_response) as mock_post:
            result = client.get_by_ids(["abc", "def"])
        assert len(result) == 2
        assert result[0]["id"] == "abc"
        sent = mock_post.call_args[1]["json"]
        assert sent["ids"] == ["abc", "def"]
        assert sent["with_payload"] is True

    def test_empty_ids_returns_empty(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"result": []}
        with patch("requests.post", return_value=mock_response):
            result = client.get_by_ids([])
        assert result == []

    def test_raises_on_non_200(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.text = "Not found"
        with patch("requests.post", return_value=mock_response):
            with pytest.raises(RuntimeError, match="get_by_ids failed"):
                client.get_by_ids(["missing"])


class TestSearch:
    def test_returns_results(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "result": [{"id": "abc", "score": 0.9, "payload": {"text": "hello"}}]
        }
        with patch("requests.post", return_value=mock_response) as mock_post:
            result = client.search(vector=[0.1] * 768, limit=5)
        assert len(result) == 1
        assert result[0]["id"] == "abc"
        sent = mock_post.call_args[1]["json"]
        assert sent["limit"] == 5
        assert {"key": "forgotten", "match": {"value": False}} in sent["filter"]["must"]

    def test_forgotten_filter_always_present(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"result": []}
        with patch("requests.post", return_value=mock_response) as mock_post:
            client.search(vector=[0.1] * 768)
        sent = mock_post.call_args[1]["json"]
        assert {"key": "forgotten", "match": {"value": False}} in sent["filter"]["must"]

    def test_raises_on_non_200(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Server error"
        with patch("requests.post", return_value=mock_response):
            with pytest.raises(RuntimeError, match="Qdrant search failed"):
                client.search(vector=[0.1] * 768)


class TestUpsert:
    def test_returns_true_on_success(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        with patch("requests.put", return_value=mock_response) as mock_put:
            result = client.upsert(point_id="abc", vector=[0.1] * 768, payload={"text": "hello"})
        assert result is True
        sent = mock_put.call_args[1]["json"]
        assert sent["points"][0]["id"] == "abc"
        assert sent["points"][0]["payload"] == {"text": "hello"}

    def test_raises_on_non_200(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.text = "Bad request"
        with patch("requests.put", return_value=mock_response):
            with pytest.raises(RuntimeError, match="Qdrant upsert failed"):
                client.upsert(point_id="abc", vector=[0.1] * 768, payload={})


class TestSoftDelete:
    def test_returns_true_on_success(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        with patch("requests.post", return_value=mock_response) as mock_post:
            result = client.soft_delete("abc")
        assert result is True
        sent = mock_post.call_args[1]["json"]
        assert sent["payload"]["forgotten"] is True
        assert "abc" in sent["points"]

    def test_raises_on_non_200(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Error"
        with patch("requests.post", return_value=mock_response):
            with pytest.raises(RuntimeError, match="Qdrant soft_delete failed"):
                client.soft_delete("abc")


class TestScrollWithFilter:
    def test_scroll_with_filter_excludes_forgotten(self):
        client = QdrantClient("http://localhost:6333", "test")
        with patch("engram_api.qdrant.requests.post") as mock_post:
            mock_post.return_value = MagicMock(
                status_code=200,
                json=lambda: {"result": {"points": [{"id": "p1", "payload": {"text": "x"}}], "next_page_offset": None}},
            )
            result = client.scroll_with_filter(must_conditions=[{"key": "lifecycle", "match": {"value": "task"}}], limit=50)
        assert result == [{"id": "p1", "payload": {"text": "x"}}]
        body = mock_post.call_args[1]["json"]
        assert body["limit"] == 50
        must = body["filter"]["must"]
        assert {"key": "forgotten", "match": {"value": False}} in must
        assert {"key": "lifecycle", "match": {"value": "task"}} in must

    def test_scroll_with_filter_raises_on_http_error(self):
        client = QdrantClient("http://localhost:6333", "test")
        with patch("engram_api.qdrant.requests.post") as mock_post:
            mock_post.return_value = MagicMock(status_code=500, text="boom")
            with pytest.raises(RuntimeError, match="scroll_with_filter failed"):
                client.scroll_with_filter(must_conditions=[], limit=10)


class TestScrollPage:
    def test_scroll_page_returns_points_and_offset(self):
        client = QdrantClient("http://localhost:6333", "test")
        with patch("engram_api.qdrant.requests.post") as mock_post:
            mock_post.return_value = MagicMock(
                status_code=200,
                json=lambda: {"result": {"points": [{"id": "p1", "payload": {}}], "next_page_offset": "cursor-1"}},
            )
            result = client.scroll_page(must_conditions=[], limit=200)
        assert result == {"points": [{"id": "p1", "payload": {}}], "next_offset": "cursor-1"}
        body = mock_post.call_args[1]["json"]
        assert body["limit"] == 200
        assert "offset" not in body
        assert {"key": "forgotten", "match": {"value": False}} in body["filter"]["must"]

    def test_scroll_page_with_offset_passes_offset_to_qdrant(self):
        client = QdrantClient("http://localhost:6333", "test")
        with patch("engram_api.qdrant.requests.post") as mock_post:
            mock_post.return_value = MagicMock(
                status_code=200,
                json=lambda: {"result": {"points": [], "next_page_offset": None}},
            )
            client.scroll_page(must_conditions=[], offset="cursor-1", limit=200)
        body = mock_post.call_args[1]["json"]
        assert body["offset"] == "cursor-1"

    def test_scroll_page_terminal_returns_none_offset(self):
        client = QdrantClient("http://localhost:6333", "test")
        with patch("engram_api.qdrant.requests.post") as mock_post:
            mock_post.return_value = MagicMock(
                status_code=200,
                json=lambda: {"result": {"points": [{"id": "last", "payload": {}}], "next_page_offset": None}},
            )
            result = client.scroll_page(must_conditions=[], limit=200)
        assert result["next_offset"] is None

    def test_scroll_page_raises_on_http_error(self):
        client = QdrantClient("http://localhost:6333", "test")
        with patch("engram_api.qdrant.requests.post") as mock_post:
            mock_post.return_value = MagicMock(status_code=500, text="boom")
            with pytest.raises(RuntimeError, match="scroll_page failed"):
                client.scroll_page(must_conditions=[], limit=10)
