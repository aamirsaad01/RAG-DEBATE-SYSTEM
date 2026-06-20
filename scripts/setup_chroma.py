"""Initialize or reset the persistent ChromaDB store under ``data/chroma_db``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vector_store.chroma_manager import (  # noqa: E402
    COLLECTION_NAME,
    get_chroma_path,
    get_or_create_collection,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or reset the Chroma document collection.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop the collection first if it exists, then recreate it empty.",
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help=f"Collection name (default: {COLLECTION_NAME}).",
    )
    args = parser.parse_args()

    root = ROOT
    path = get_chroma_path(root)
    col = get_or_create_collection(args.collection, project_root=root, reset=args.reset)
    count = col.count()
    print(f"Chroma path: {path}")
    print(f"Collection: {args.collection!r} — vectors stored: {count}")


if __name__ == "__main__":
    main()
