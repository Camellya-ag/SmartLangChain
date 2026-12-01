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
            with patch.dict(os.environ, environment), patch.object(sys, "argv", args), \
                    patch("urllib.request.urlopen", side_effect=respond), contextlib.redirect_stdout(output):
                runpy.run_path(str(EXAMPLE), run_name="__main__")

        self.assertEqual([url.rsplit("/", 1)[-1] for url, _ in requests],
                         ["embeddings", "embeddings", "completions"])
        self.assertEqual([payload["model"] for _, payload in requests], ["embed", "embed", "chat"])
        self.assertIn("检索器如何查找文档", requests[-1][1]["messages"][0]["content"])
        self.assertIn("模拟答案 [1]", output.getvalue())
        self.assertIn("用户资料：检索器查找文档", requests[-1][1]["messages"][0]["content"])
        self.assertIn("参考文件: guide.md", output.getvalue())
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
                with self.subTest(args=args), patch.dict(os.environ, environment), \
                        patch.object(sys, "argv", [str(EXAMPLE), "--real-model", *args]), \
                        patch("urllib.request.urlopen") as send, contextlib.redirect_stderr(errors), \
                        self.assertRaises(SystemExit):
                    runpy.run_path(str(EXAMPLE), run_name="__main__")
                self.assertIn(message, errors.getvalue())
                send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
