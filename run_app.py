from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.headless",
        "true",
        "--server.port",
        "8501",
    ]

    print("Launching AI Helpdesk app...")
    print(f"Working directory: {ROOT}")
    print("Open http://localhost:8501 in your browser")

    try:
        subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
    except KeyboardInterrupt:
        print("\nShutting down the app.")


if __name__ == "__main__":
    main()
