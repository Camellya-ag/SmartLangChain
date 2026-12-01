import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "retrieval_qa.py"


class RetrievalQAExampleTest(unittest.TestCase):
    def test_real_model_connects_embeddings_and_chat_with_sources(self):
        requests = []

        def respond(request, timeout):
            payload = json.loads(request.data)
            requests.append((request.full_url, payload))
            if request.full_url.endswith("/embeddings"):
                data = {"data": [{"index": i, "embedding": [1.0, 0.0]}
                                 for i in range(len(payload["input"]))]}
            else:
                data = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant",
                                                                           "content": "模拟答案 [1]"}}]}
            return io.BytesIO(json.dumps(data).encode())

        environment = {"SMARTLANGCHAIN_API_KEY": "secret", "SMARTLANGCHAIN_BASE_URL": "https://example.test/v1",
                       "SMARTLANGCHAIN_MODEL": "chat", "SMARTLANGCHAIN_EMBEDDING_MODEL": "embed"}
        output = io.StringIO()
        with patch.dict(os.environ, environment), patch.object(sys, "argv", [str(EXAMPLE), "--real-model"]), \
                patch("urllib.request.urlopen", side_effect=respond), contextlib.redirect_stdout(output):
            runpy.run_path(str(EXAMPLE), run_name="__main__")

        self.assertEqual([url.rsplit("/", 1)[-1] for url, _ in requests],
                         ["embeddings", "embeddings", "completions"])
        self.assertEqual([payload["model"] for _, payload in requests], ["embed", "embed", "chat"])
        self.assertIn("检索器如何查找文档", requests[-1][1]["messages"][0]["content"])
        self.assertIn("模拟答案 [1]", output.getvalue())
        self.assertIn("参考文件:", output.getvalue())


if __name__ == "__main__":
    unittest.main()
