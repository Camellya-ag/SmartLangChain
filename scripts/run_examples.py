"""Run every bundled example offline against the installed package."""
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent


def main():
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    for name in ("SMARTLANGCHAIN_API_KEY", "SMARTLANGCHAIN_BASE_URL", "SMARTLANGCHAIN_MODEL",
                 "SMARTLANGCHAIN_EMBEDDING_API_KEY", "SMARTLANGCHAIN_EMBEDDING_BASE_URL",
                 "SMARTLANGCHAIN_EMBEDDING_MODEL"):
        environment.pop(name, None)
    for example in sorted((ROOT / "examples").glob("*.py")):
        print(f"+ {example.relative_to(ROOT)}", flush=True)
        subprocess.run([sys.executable, example], cwd=ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
