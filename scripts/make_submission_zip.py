#!/usr/bin/env python3
"""Build a portable submission zip (no .venv, caches, or local DB blobs)."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

EXCLUDE_DIRS = frozenset({
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".cursor",
    "chroma_db",
    ".chroma",
    ".mypy_cache",
    ".ruff_cache",
})
EXCLUDE_FILES = frozenset({".env"})  # never bundle secrets; use .env.example
EXCLUDE_SUFFIXES = (".pyc", ".pyo")


def should_skip(parts: tuple[str, ...]) -> bool:
    return any(p in EXCLUDE_DIRS for p in parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root (default: rag-debate-system)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "rag-debate-system-submission.zip",
        help="Output zip path",
    )
    parser.add_argument(
        "--prefix",
        default="rag-debate-system",
        help="Top-level folder name inside the zip",
    )
    args = parser.parse_args()

    root: Path = args.root.resolve()
    out: Path = args.output.resolve()
    prefix = Path(args.prefix)

    added = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.name in EXCLUDE_FILES:
                continue
            if path.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            rel = path.relative_to(root)
            if should_skip(rel.parts):
                continue
            arc = prefix / rel
            zf.write(path, arcname=str(arc))
            added += 1

    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Wrote {out} ({added} files, {size_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
