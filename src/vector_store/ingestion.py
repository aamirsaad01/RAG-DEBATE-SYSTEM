"""Load documents (.txt, .md, .pdf), chunk, embed, and upsert into ChromaDB."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from pypdf import PdfReader

from src.vector_store.chroma_manager import COLLECTION_NAME, get_or_create_collection
from src.vector_store.embeddings import embed_texts, get_sentence_transformer

CHUNK_TOKENS = 512
OVERLAP_TOKENS = 50

_FOLDER_DOC_TYPE = {
    "policy_documents": "policy",
    "research_papers": "research",
    "legal_texts": "legal",
}


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _infer_doc_type(path: Path) -> str:
    for folder, dtype in _FOLDER_DOC_TYPE.items():
        if folder in path.parts:
            return dtype
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "legal"
    return "general"


def load_raw_text(path: Path) -> str:
    """Read plaintext from ``.txt``, ``.md``, or ``.pdf``."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        parts: list[str] = []
        for page in reader.pages:
            try:
                t = page.extract_text()
            except Exception:
                t = ""
            if t:
                parts.append(t)
        return "\n\n".join(parts).strip()
    msg = f"Unsupported file type: {path.suffix}"
    raise ValueError(msg)


def _encode_long_text(tokenizer, text: str, char_block: int = 4000) -> list[int]:
    """
    Map text to token ids without a single huge ``encode`` call (avoids pathological
    memory use and spurious length warnings on long documents).
    """
    if len(text) <= char_block:
        return tokenizer.encode(text, add_special_tokens=False)
    ids: list[int] = []
    for i in range(0, len(text), char_block):
        block = text[i : i + char_block]
        ids.extend(tokenizer.encode(block, add_special_tokens=False))
    return ids


def chunk_text_by_tokens(
    text: str,
    *,
    tokenizer,
    chunk_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[str]:
    """Split ``text`` into overlapping token windows using the embedding tokenizer."""
    text = text.strip()
    if not text:
        return []

    encoded = _encode_long_text(tokenizer, text)
    if not encoded:
        return []

    step = max(chunk_tokens - overlap_tokens, 1)
    chunks: list[str] = []
    start = 0
    while start < len(encoded):
        end = min(start + chunk_tokens, len(encoded))
        chunk_ids = encoded[start:end]
        chunk_str = tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
        if chunk_str:
            chunks.append(chunk_str)
        if end >= len(encoded):
            break
        start += step

    return chunks


def _stable_chunk_id(source: str, index: int, content: str) -> str:
    digest = hashlib.sha256(f"{source}|{index}|{content}".encode("utf-8")).hexdigest()[:24]
    stem = Path(source).stem[:80]
    return f"{stem}_{index}_{digest}"


def ingest_files(
    paths: Iterable[Path | str],
    *,
    collection_name: str = COLLECTION_NAME,
    chunk_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    project_root: Path | None = None,
    reset_collection: bool = False,
    batch_embed_size: int = 32,
) -> int:
    """
    Ingest supported files into Chroma.

    Returns number of chunk rows added.
    """
    root = project_root or Path(__file__).resolve().parents[2]
    paths = [Path(p).resolve() for p in paths]

    model = get_sentence_transformer(root)
    tokenizer = model.tokenizer
    collection = get_or_create_collection(
        collection_name,
        project_root=root,
        reset=reset_collection,
    )

    all_ids: list[str] = []
    all_docs: list[str] = []
    all_metas: list[dict[str, Any]] = []

    ts = _utc_timestamp()
    for path in paths:
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in {".txt", ".md", ".pdf"}:
            continue

        text = load_raw_text(path)
        chunks = chunk_text_by_tokens(
            text,
            tokenizer=tokenizer,
            chunk_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
        )
        if not chunks:
            continue

        source_str = str(path)
        doc_type = _infer_doc_type(path)
        for i, chunk in enumerate(chunks):
            cid = _stable_chunk_id(source_str, i, chunk)
            all_ids.append(cid)
            all_docs.append(chunk)
            all_metas.append(
                {
                    "source": source_str,
                    "doc_type": doc_type,
                    "timestamp": ts,
                    "chunk_index": i,
                }
            )

    if not all_ids:
        return 0

    embeddings = embed_texts(
        all_docs,
        project_root=root,
        batch_size=batch_embed_size,
        normalize_embeddings=True,
    )

    collection.add(
        ids=all_ids,
        embeddings=embeddings.tolist(),
        documents=all_docs,
        metadatas=all_metas,
    )
    return len(all_ids)


def ingest_directory(
    directory: Path | str,
    *,
    recursive: bool = True,
    **kwargs: Any,
) -> int:
    """Ingest all ``.txt`` / ``.md`` / ``.pdf`` under ``directory``."""
    root_dir = Path(directory).resolve()
    if not root_dir.is_dir():
        return 0

    paths: list[Path] = []
    for ext in (".txt", ".md", ".pdf"):
        if recursive:
            paths.extend(root_dir.rglob(f"*{ext}"))
        else:
            paths.extend(root_dir.glob(f"*{ext}"))
    paths = [p for p in paths if p.is_file()]
    paths = sorted({p.resolve() for p in paths})
    return ingest_files(paths, **kwargs)
