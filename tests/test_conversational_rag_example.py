import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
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
        args = [str(EXAMPLE), "--real-model", "--interactive"]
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
        self.assertIn("检索问题： 检索器有什么作用？", output.getvalue())
        self.assertIn("guide.md", output.getvalue())


if __name__ == "__main__":
    unittest.main()
