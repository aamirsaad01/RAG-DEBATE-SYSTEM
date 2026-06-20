"""Backward-compatible wrapper — delegates to ``scripts/ingest_documents.py``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "ingest_documents.py"
    env = {**os.environ, "PYTHONPATH": str(root)}
    code = subprocess.call([sys.executable, str(script), *sys.argv[1:]], cwd=str(root), env=env)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
