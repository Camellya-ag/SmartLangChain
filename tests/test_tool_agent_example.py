import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "tool_agent.py"


class ToolAgentExampleTest(unittest.TestCase):
    def test_real_model_tool_loop_and_history(self):
        requests = []
        responses = [
            {"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
             "tool_calls": [{"id": "call-1", "type": "function", "function": {
                 "name": "add", "arguments": '{"a":12,"b":30}'}}]}},
            {"finish_reason": "stop", "message": {"role": "assistant", "content": "42"}},
            {"finish_reason": "stop", "message": {"role": "assistant", "content": "刚才是 42"}},
        ]

        def respond(request, timeout):
            requests.append(json.loads(request.data))
            return io.BytesIO(json.dumps({"choices": [responses.pop(0)]}).encode())

        environment = {"SMARTLANGCHAIN_API_KEY": "secret", "SMARTLANGCHAIN_BASE_URL": "https://example.test/v1",
                       "SMARTLANGCHAIN_MODEL": "chat"}
        output = io.StringIO()
        with patch.dict(os.environ, environment), patch.object(sys, "argv", [str(EXAMPLE), "--real-model"]), \
                patch("urllib.request.urlopen", side_effect=respond), contextlib.redirect_stdout(output):
            runpy.run_path(str(EXAMPLE), run_name="__main__")
        self.assertEqual(requests[0]["tools"][0]["function"]["name"], "add")
        self.assertEqual(requests[1]["messages"][-1]["content"], "42")
        self.assertEqual([message["role"] for message in requests[2]["messages"]], ["user", "assistant", "user"])
        self.assertEqual(output.getvalue().splitlines(), ["42", "刚才是 42"])

    def test_default_is_offline_even_with_model_configuration(self):
        environment = {"SMARTLANGCHAIN_API_KEY": "secret", "SMARTLANGCHAIN_BASE_URL": "https://example.test/v1",
                       "SMARTLANGCHAIN_MODEL": "chat"}
        with patch.dict(os.environ, environment), patch.object(sys, "argv", [str(EXAMPLE)]), \
                patch("urllib.request.urlopen") as send, contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(EXAMPLE), run_name="__main__")
        send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
