import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "basic_rag.py"


class BasicRagExampleTest(unittest.TestCase):
    def run_example(self, arguments, environment):
        return subprocess.run([sys.executable, str(EXAMPLE), *arguments], cwd=ROOT, env=environment,
                              capture_output=True, text=True, encoding="utf-8", timeout=10)

    def test_default_stays_offline_with_model_environment(self):
        environment = os.environ.copy()
        environment.update({"PYTHONUTF8": "1", "SMARTLANGCHAIN_API_KEY": "test-key",
                            "SMARTLANGCHAIN_MODEL": "test-model",
                            "SMARTLANGCHAIN_BASE_URL": "http://127.0.0.1:1"})
        result = self.run_example([], environment)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("示例回答", result.stdout)

    def test_real_model_reports_missing_configuration(self):
        environment = os.environ.copy()
        environment.update({"PYTHONUTF8": "1", "SMARTLANGCHAIN_API_KEY": "test-secret"})
        environment.pop("SMARTLANGCHAIN_MODEL", None)
        environment.pop("SMARTLANGCHAIN_BASE_URL", None)
        result = self.run_example(["--real-model"], environment)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SMARTLANGCHAIN_MODEL", result.stderr)
        self.assertIn("SMARTLANGCHAIN_BASE_URL", result.stderr)
        self.assertNotIn("test-secret", result.stderr)


if __name__ == "__main__":
    unittest.main()
