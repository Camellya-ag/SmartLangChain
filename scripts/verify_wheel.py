"""Build and exercise the wheel in a clean environment outside the checkout."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parent.parent


def run(arguments, *, cwd, env):
    print("+", " ".join(str(argument) for argument in arguments), flush=True)
    subprocess.run([str(argument) for argument in arguments], cwd=cwd, env=env, check=True)


def main():
    environment = os.environ.copy()
    for variable in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
        environment.pop(variable, None)
    environment["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryDirectory(prefix="smartlangchain-wheel-") as directory:
        work = Path(directory)
        source = work / "source"
        source.mkdir()
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy2(ROOT / name, source / name)
        shutil.copytree(ROOT / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
        wheels = work / "wheels"
        wheels.mkdir()
        run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", wheels, source], cwd=work, env=environment)
        candidates = list(wheels.glob("smartlangchain-*.whl"))
        if len(candidates) != 1:
            raise RuntimeError("Expected exactly one smartlangchain wheel")
        wheel = candidates[0]
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            if not any(name.endswith(".dist-info/METADATA") for name in names):
                raise RuntimeError("Wheel is missing package metadata")
            if not any(name.lower().endswith("/license") for name in names):
                raise RuntimeError("Wheel is missing its license")
        venv = work / "venv"
        run([sys.executable, "-m", "venv", venv], cwd=work, env=environment)
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run([python, "-m", "pip", "install", "--no-index", "--no-deps", wheel], cwd=work, env=environment)
        check = (
            "import pathlib, sys, importlib.metadata, smartlangchain; "
            "p = pathlib.Path(smartlangchain.__file__).resolve(); "
            "assert p.is_relative_to(pathlib.Path(sys.prefix).resolve()), p; "
            "missing = [name for name in smartlangchain.__all__ if not hasattr(smartlangchain, name)]; "
            "assert not missing, missing; "
            "print('Installed:', importlib.metadata.version('smartlangchain'), p)"
        )
        run([python, "-I", "-c", check], cwd=work, env=environment)
        run([python, "-I", "-m", "unittest", "discover", "-s", ROOT / "tests", "-q"], cwd=work, env=environment)


if __name__ == "__main__":
    main()
