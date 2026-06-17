import unittest
from unittest.mock import patch, MagicMock
from engram_api.embeddings import embed_text, EMBED_MODEL, OLLAMA_URL


class TestEmbeddings(unittest.TestCase):

    @patch('engram_api.embeddings.requests.post')
    def test_embed_text_returns_vector(self, mock_post):
        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: {"data": [{"embedding": [0.1] * 768, "index": 0, "object": "embedding"}], "object": "list", "model": "nomic-embed-text:latest"}
        )
        result = embed_text("hello world")
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 768)
        self.assertAlmostEqual(result[0], 0.1)

    @patch('engram_api.embeddings.requests.post')
    def test_embed_text_raises_on_http_error(self, mock_post):
        mock_post.return_value = MagicMock(status_code=500, text="Internal Server Error")
        with self.assertRaises(RuntimeError):
            embed_text("hello world")

    @patch('engram_api.embeddings.requests.post')
    def test_embed_text_calls_correct_model(self, mock_post):
        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: {"data": [{"embedding": [0.0] * 768, "index": 0, "object": "embedding"}], "object": "list"}
        )
        embed_text("test query")
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        self.assertEqual(payload['model'], EMBED_MODEL)
        self.assertEqual(payload['input'], "test query")

    def test_constants_set(self):
        self.assertEqual(EMBED_MODEL, "nomic-embed-text:latest")
        self.assertIn("11434", OLLAMA_URL)


if __name__ == '__main__':
    unittest.main()
