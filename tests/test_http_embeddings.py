import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from smartlangchain import Document, InMemoryVectorStore, OpenAICompatibleEmbeddings


def response(data):
    return io.BytesIO(json.dumps({"data": data}).encode("utf-8"))


class HTTPEmbeddingsTest(unittest.TestCase):
    def setUp(self):
        self.model = OpenAICompatibleEmbeddings("model", "secret", "https://example.test/v1/", batch_size=2)

    def test_batch_order_request_and_query(self):
        results = [response([{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]),
                   response([{"index": 0, "embedding": [1, 1]}])]
        with patch("urllib.request.urlopen", side_effect=results) as send:
            vectors = self.model.embed_documents(["first", "second", "third"])
        self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        self.assertEqual(send.call_count, 2)
        request = send.call_args_list[0].args[0]
        self.assertEqual(request.full_url, "https://example.test/v1/embeddings")
        self.assertEqual(json.loads(request.data), {"model": "model", "input": ["first", "second"],
                                                    "encoding_format": "float"})
        self.assertEqual(request.get_header("Authorization"), "Bearer secret")
        with patch("urllib.request.urlopen", return_value=response([{"index": 0, "embedding": [0.5, 1]}])):
            self.assertEqual(self.model.embed_query("query"), [0.5, 1.0])

    def test_integrates_with_vector_store(self):
        results = [response([{"index": 0, "embedding": [1, 0]}, {"index": 1, "embedding": [0, 1]}]),
                   response([{"index": 0, "embedding": [0.1, 1]}])]
        with patch("urllib.request.urlopen", side_effect=results):
            store = InMemoryVectorStore(self.model)
            store.add_documents([Document("first"), Document("second")])
            self.assertEqual(store.as_retriever(k=1).invoke("query")[0].text, "second")

    def test_bad_responses_and_http_errors(self):
        bad_data = [[{"index": 0, "embedding": [1]}, {"index": 0, "embedding": [2]}],
                    [{"index": 2, "embedding": [1]}, {"index": 1, "embedding": [2]}],
                    [{"index": 0, "embedding": [1]}, {"index": 1, "embedding": [1, 2]}],
                    [{"index": 0, "embedding": [True]}, {"index": 1, "embedding": [2]}],
                    [{"index": 0, "embedding": [float("nan")]}, {"index": 1, "embedding": [2]}]]
        for data in bad_data:
            with self.subTest(data=data), patch("urllib.request.urlopen", return_value=response(data)):
                with self.assertRaisesRegex(ValueError, "Invalid embedding API response"):
                    self.model.embed_documents(["a", "b"])
        error_body = io.BytesIO(b"error")
        error = urllib.error.HTTPError("https://example.test", 429, "Too Many Requests", {}, error_body)
        with patch("urllib.request.urlopen", side_effect=error), self.assertRaisesRegex(RuntimeError, "HTTP 429"):
            self.model.embed_query("a")
        self.assertTrue(error_body.closed)
        with patch("urllib.request.urlopen", side_effect=TimeoutError()), self.assertRaises(RuntimeError):
            self.model.embed_query("a")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b"not json")):
            with self.assertRaisesRegex(ValueError, "Invalid embedding API response"):
                self.model.embed_query("a")

    def test_later_batch_failure_does_not_change_store(self):
        store = InMemoryVectorStore(self.model)
        first = response([{"index": 0, "embedding": [1, 0]}, {"index": 1, "embedding": [0, 1]}])
        second = response([{"index": 0, "embedding": [1, 2, 3]}])
        with patch("urllib.request.urlopen", side_effect=[first, second]):
            with self.assertRaises(ValueError):
                store.add_documents([Document("a"), Document("b"), Document("c")])
        self.assertEqual(store.as_retriever().invoke("query"), [])

    def test_inputs_do_not_call_network(self):
        with patch("urllib.request.urlopen") as send:
            self.assertEqual(self.model.embed_documents([]), [])
            with self.assertRaises(ValueError):
                self.model.embed_query("")
            with self.assertRaises(TypeError):
                self.model.embed_documents(["valid", 1])
            send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
