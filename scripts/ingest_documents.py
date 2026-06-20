"""CLI to ingest .txt / .md / .pdf documents into ChromaDB."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vector_store.ingestion import ingest_directory, ingest_files  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk, embed, and upsert documents into Chroma.")
    parser.add_argument(
        "paths",
        nargs="*",
        help="Files or directories to ingest (defaults to data/documents).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        default=True,
        help="When ingesting a directory, include subfolders (default: true).",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_false",
        dest="recursive",
        help="Only scan the top level of a directory.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear the collection before ingesting.",
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=512,
        help="Target chunk size in tokenizer tokens (default: 512).",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=50,
        help="Token overlap between chunks (default: 50).",
    )
    args = parser.parse_args()

    targets = args.paths or [str(ROOT / "data" / "documents")]
    total = 0
    reset_collection = args.reset
    for raw in targets:
        p = Path(raw).expanduser()
        if not p.exists():
            print(f"Skip missing path: {p}", file=sys.stderr)
            continue
        if p.is_dir():
            n = ingest_directory(
                p,
                recursive=args.recursive,
                project_root=ROOT,
                reset_collection=reset_collection,
                chunk_tokens=args.chunk_tokens,
                overlap_tokens=args.overlap_tokens,
            )
        else:
            n = ingest_files(
                [p],
                project_root=ROOT,
                reset_collection=reset_collection,
                chunk_tokens=args.chunk_tokens,
                overlap_tokens=args.overlap_tokens,
            )
        reset_collection = False
        total += n
        print(f"Ingested {n} chunks from {p}")

    print(f"Done. Total new chunks added this run: {total}")


if __name__ == "__main__":
    main()
