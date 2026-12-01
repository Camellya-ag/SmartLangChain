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


EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "conversational_rag.py"


class ConversationalRagExampleTest(unittest.TestCase):
    def test_real_model_receives_history_for_rewrite(self):
        requests = []
        answers = iter(["检索器查找资料。", "检索器有什么作用？", "检索器查找相关文档 [1]。"])

        def respond(request, timeout):
            requests.append(json.loads(request.data))
            data = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": next(answers)}}]}
            return io.BytesIO(json.dumps(data).encode())

        environment = {"SMARTLANGCHAIN_API_KEY": "secret", "SMARTLANGCHAIN_BASE_URL": "https://example.test/v1",
                       "SMARTLANGCHAIN_MODEL": "chat"}
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "guide.md").write_text("用户文档：检索器查找相关资料。", encoding="utf-8")
            args = [str(EXAMPLE), "--real-model", "--interactive", "--directory", directory]
            with patch.dict(os.environ, environment, clear=True), patch.object(sys, "argv", args), \
                    patch("builtins.input", side_effect=["检索器是什么？", "  ", "它有什么作用？", "exit"]), \
                    patch("urllib.request.urlopen", side_effect=respond), contextlib.redirect_stdout(output):
                runpy.run_path(str(EXAMPLE), run_name="__main__")
        self.assertEqual(len(requests), 3)
        messages = requests[1]["messages"]
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "user"])
        self.assertEqual([message["content"] for message in messages[1:]],
                         ["检索器是什么？", "检索器查找资料。", "它有什么作用？"])
        self.assertIn("检索器有什么作用？", requests[2]["messages"][0]["content"])
        self.assertIn("用户文档：检索器查找相关资料", requests[2]["messages"][0]["content"])
        self.assertIn("检索问题： 检索器有什么作用？", output.getvalue())
        self.assertIn("guide.md", output.getvalue())

    def test_custom_documents_are_retrieved_in_interactive_followup_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "notes", "fruit.md")
            path.parent.mkdir()
            path.write_text("香蕉是一种黄色的水果。", encoding="utf-8")
            args = [str(EXAMPLE), "--directory", directory, "--interactive"]
            output = io.StringIO()
            with patch.object(sys, "argv", args), patch("builtins.input", side_effect=["香蕉是什么？", "它是什么颜色？", "它长在哪里？", "退出"]), \
                    patch("urllib.request.urlopen") as send, contextlib.redirect_stdout(output):
                runpy.run_path(str(EXAMPLE), run_name="__main__")
            send.assert_not_called()
            self.assertIn("检索问题： 香蕉是什么？ 它是什么颜色？", output.getvalue())
            self.assertIn("检索问题： 香蕉是什么？ 它是什么颜色？ 它长在哪里？", output.getvalue())
            self.assertEqual(output.getvalue().count("离线演示：已检索到资料"), 3)
            self.assertEqual(output.getvalue().count(repr(str(Path("notes") / "fruit.md"))), 3)

    def test_invalid_directory_stops_before_model_request(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "empty.txt").write_text("  ", encoding="utf-8")
            environment = {"SMARTLANGCHAIN_API_KEY": "secret", "SMARTLANGCHAIN_BASE_URL": "https://example.test/v1",
                           "SMARTLANGCHAIN_MODEL": "chat"}
            with patch.dict(os.environ, environment, clear=True), \
                    patch.object(sys, "argv", [str(EXAMPLE), "--real-model", "--directory", directory]), \
                    patch("urllib.request.urlopen") as send, contextlib.redirect_stderr(io.StringIO()) as errors, \
                    self.assertRaises(SystemExit):
                runpy.run_path(str(EXAMPLE), run_name="__main__")
            self.assertIn("没有可用", errors.getvalue())
            send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
