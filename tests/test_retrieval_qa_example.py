import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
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
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "guide.md").write_text("用户资料：检索器查找文档。", encoding="utf-8")
            args = [str(EXAMPLE), "--real-model", "--directory", directory, "--question", "检索器如何查找文档？"]
            with patch.dict(os.environ, environment, clear=True), patch.object(sys, "argv", args), \
                    patch("urllib.request.urlopen", side_effect=respond), contextlib.redirect_stdout(output):
                runpy.run_path(str(EXAMPLE), run_name="__main__")

        self.assertEqual([url.rsplit("/", 1)[-1] for url, _ in requests],
                         ["embeddings", "embeddings", "completions"])
        self.assertEqual([payload["model"] for _, payload in requests], ["embed", "embed", "chat"])
        self.assertIn("检索器如何查找文档", requests[-1][1]["messages"][0]["content"])
        self.assertIn("模拟答案 [1]", output.getvalue())
        self.assertIn("用户资料：检索器查找文档", requests[-1][1]["messages"][0]["content"])
        self.assertIn("参考文件 [1]: guide.md", output.getvalue())
        self.assertIn("参考片段: 用户资料：检索器查找文档。", output.getvalue())

    def test_offline_custom_documents_and_empty_search(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "notes", "guide.md")
            source.parent.mkdir()
            source.write_text("提示模板将问题和上下文组合起来。", encoding="utf-8")
            for question, expected in [("提示模板", "参考片段: 提示模板"),
                                       ("???", "没有找到相关资料")]:
                output = io.StringIO()
                args = [str(EXAMPLE), "--directory", directory, "--question", question]
                with self.subTest(question=question), patch.object(sys, "argv", args), \
                        patch("urllib.request.urlopen") as send, contextlib.redirect_stdout(output):
                    runpy.run_path(str(EXAMPLE), run_name="__main__")
                send.assert_not_called()
                self.assertIn(expected, output.getvalue())
                if question == "提示模板":
                    self.assertIn(str(Path("notes") / "guide.md"), output.getvalue())
                    self.assertIn("离线演示", output.getvalue())

    def test_invalid_inputs_do_not_call_remote_service(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "empty.txt").write_text("  \n", encoding="utf-8")
            environment = {"SMARTLANGCHAIN_API_KEY": "secret", "SMARTLANGCHAIN_BASE_URL": "https://example.test/v1",
                           "SMARTLANGCHAIN_MODEL": "chat", "SMARTLANGCHAIN_EMBEDDING_MODEL": "embed"}
            for args, message in [(["--directory", directory], "没有可用"), (["--question", "  "], "问题不能为空")]:
                errors = io.StringIO()
                with self.subTest(args=args), patch.dict(os.environ, environment, clear=True), \
                        patch.object(sys, "argv", [str(EXAMPLE), "--real-model", *args]), \
                        patch("urllib.request.urlopen") as send, contextlib.redirect_stderr(errors), \
                        self.assertRaises(SystemExit):
                    runpy.run_path(str(EXAMPLE), run_name="__main__")
                self.assertIn(message, errors.getvalue())
                send.assert_not_called()

    def test_top_k_and_similarity_threshold_control_sources(self):
        requests = []

        def respond(request, timeout):
            payload = json.loads(request.data)
            requests.append(request.full_url)
            if request.full_url.endswith("/embeddings"):
                vectors = [[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in payload["input"]]
                data = {"data": [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]}
            else:
                data = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
            return io.BytesIO(json.dumps(data).encode())

        environment = {"SMARTLANGCHAIN_API_KEY": "secret", "SMARTLANGCHAIN_BASE_URL": "https://example.test/v1",
                       "SMARTLANGCHAIN_MODEL": "chat", "SMARTLANGCHAIN_EMBEDDING_MODEL": "embed"}
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "a.txt").write_text("alpha", encoding="utf-8")
            Path(directory, "b.txt").write_text("beta", encoding="utf-8")
            for threshold, expected_count, expect_chat in [("-1", 2, True), ("0.7", 1, True), ("1", 0, False)]:
                requests.clear()
                output = io.StringIO()
                # The query has cosine similarity 0.8 with alpha and 0.6 with beta.
                def response_for_query(request, timeout):
                    if request.full_url.endswith("/embeddings") and json.loads(request.data)["input"] == ["query"]:
                        requests.append(request.full_url)
                        return io.BytesIO(b'{"data":[{"index":0,"embedding":[0.8,0.6]}]}')
                    return respond(request, timeout)
                args = [str(EXAMPLE), "--real-model", "--directory", directory, "--question", "query",
                        "--top-k", "2", "--min-score", threshold]
                with self.subTest(threshold=threshold), patch.dict(os.environ, environment, clear=True), \
                        patch.object(sys, "argv", args), patch("urllib.request.urlopen", side_effect=response_for_query), \
                        contextlib.redirect_stdout(output):
                    runpy.run_path(str(EXAMPLE), run_name="__main__")
                self.assertEqual(output.getvalue().count("参考文件 ["), expected_count)
                self.assertEqual(any(url.endswith("/chat/completions") for url in requests), expect_chat)

    def test_separate_embedding_credentials_and_incomplete_configuration(self):
        requests = []

        def respond(request, timeout):
            requests.append((request.full_url, request.get_header("Authorization")))
            payload = json.loads(request.data)
            if request.full_url.endswith("/embeddings"):
                data = {"data": [{"index": i, "embedding": [1.0]} for i in range(len(payload["input"]))]}
            else:
                data = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
            return io.BytesIO(json.dumps(data).encode())

        environment = {"SMARTLANGCHAIN_API_KEY": "chat-secret", "SMARTLANGCHAIN_BASE_URL": "https://chat.test/v1",
                       "SMARTLANGCHAIN_MODEL": "chat", "SMARTLANGCHAIN_EMBEDDING_MODEL": "embed",
                       "SMARTLANGCHAIN_EMBEDDING_API_KEY": "embedding-secret",
                       "SMARTLANGCHAIN_EMBEDDING_BASE_URL": "https://embedding.test/v1"}
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "guide.txt").write_text("文档", encoding="utf-8")
            args = [str(EXAMPLE), "--real-model", "--directory", directory]
            with patch.dict(os.environ, environment, clear=True), patch.object(sys, "argv", args), \
                    patch("urllib.request.urlopen", side_effect=respond), contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(EXAMPLE), run_name="__main__")
            self.assertEqual(requests, [("https://embedding.test/v1/embeddings", "Bearer embedding-secret"),
                                        ("https://embedding.test/v1/embeddings", "Bearer embedding-secret"),
                                        ("https://chat.test/v1/chat/completions", "Bearer chat-secret")])
            for missing in ("SMARTLANGCHAIN_EMBEDDING_API_KEY", "SMARTLANGCHAIN_EMBEDDING_BASE_URL"):
                incomplete = {key: value for key, value in environment.items() if key != missing}
                with self.subTest(missing=missing), patch.dict(os.environ, incomplete, clear=True), \
                        patch.object(sys, "argv", args), patch("urllib.request.urlopen") as send, \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runpy.run_path(str(EXAMPLE), run_name="__main__")
                send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
