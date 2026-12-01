import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "retrieval_tool_agent.py"


class RetrievalToolAgentExampleTest(unittest.TestCase):
    def test_offline_empty_result_and_real_model_tool_loop(self):
        output = io.StringIO()
        with patch.object(sys, "argv", [str(EXAMPLE), "--question", "???"]), \
                patch("urllib.request.urlopen") as send, contextlib.redirect_stdout(output):
            runpy.run_path(str(EXAMPLE), run_name="__main__")
        send.assert_not_called()
        self.assertIn("离线模型收到检索结果：[]", output.getvalue())

        requests = []
        responses = iter([
            {"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
             "tool_calls": [{"id": "x", "type": "function", "function": {
                 "name": "search_docs", "arguments": '{"query":"检索器"}'}}]}},
            {"finish_reason": "stop", "message": {"role": "assistant", "content": "根据 retrieval.md，检索器查找资料。"}},
        ])

        def respond(request, timeout):
            requests.append(json.loads(request.data))
            return io.BytesIO(json.dumps({"choices": [next(responses)]}).encode())

        environment = {"SMARTLANGCHAIN_API_KEY": "secret", "SMARTLANGCHAIN_BASE_URL": "https://example.test/v1",
                       "SMARTLANGCHAIN_MODEL": "chat"}
        output = io.StringIO()
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(sys, "argv", [str(EXAMPLE), "--real-model"]), \
                patch("urllib.request.urlopen", side_effect=respond), contextlib.redirect_stdout(output):
            runpy.run_path(str(EXAMPLE), run_name="__main__")
        self.assertEqual(requests[0]["tools"][0]["function"]["name"], "search_docs")
        result = json.loads(requests[1]["messages"][-1]["content"])
        self.assertEqual(result, [{"source": "retrieval.md", "text": "检索器根据问题查找相关文档。"}])
        self.assertIn("根据 retrieval.md", output.getvalue())


if __name__ == "__main__":
    unittest.main()
