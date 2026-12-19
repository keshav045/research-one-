"""Launch ResearchLens locally with an optional Streamlit-only demo mode."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
VENV_PYTHON = ROOT_DIR / "venv" / "Scripts" / "python.exe"
if not VENV_PYTHON.exists():
    VENV_PYTHON = Path(sys.executable)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Run only the local UI with private session history and tracing off.")
    args = parser.parse_args()
    env = os.environ.copy()
    commands = {}
    if args.demo:
        env.update(RESEARCHLENS_DEMO="1", LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    else:
        # Streamlit runs its own pipeline. Avoid loading a second set of idle models.
        env.setdefault("SKIP_MODEL_WARMUP", "true")
        commands["API"] = ["uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"]
        print("API documentation at http://127.0.0.1:8000/docs")

    commands["Workspace"] = [
        "streamlit", "run", "streamlit_app.py", "--server.port", "8501",
        "--server.address", "127.0.0.1", "--server.headless", "false",
        "--browser.serverAddress", "127.0.0.1",
    ]
    print("Opening ResearchLens at http://127.0.0.1:8501")
    print("Press Ctrl+C to stop.")
    processes = {}
    try:
        for name, command in commands.items():
            processes[name] = subprocess.Popen([str(VENV_PYTHON), "-m", *command], cwd=ROOT_DIR, env=env)
        while True:
            for name, proc in processes.items():
                if proc.poll() is not None:
                    print(f"{name} stopped with exit code {proc.returncode}.")
                    return proc.returncode
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        for proc in processes.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in processes.values():
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    sys.exit(main())

