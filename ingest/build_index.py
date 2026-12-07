"""Embedding and hybrid index builder (FAISS + BM25) (design doc §5 & §6.1).

Reads ``data/chunks.jsonl``, encodes ``embed_text`` with ``BAAI/bge-small-en-v1.5``
(normalised vectors for cosine similarity via ``IndexFlatIP``), builds a
``BM25Okapi`` lexical index, and persists both to ``data/index/``.
"""

from __future__ import annotations

import json
import os
import pickle
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT_DIR / "data" / "chunks.jsonl"
INDEX_DIR = ROOT_DIR / "data" / "index"
DEFAULT_EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving dotted labels like 'table 3.5.1'."""
    return TOKEN_RE.findall(text.lower())


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[dict[str, Any]]:
    """Load chunks from JSONL."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found at {chunks_path}")
    chunks: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def build_index(
    chunks_path: Path = CHUNKS_PATH,
    index_dir: Path = INDEX_DIR,
    model_name: str = DEFAULT_EMBED_MODEL,
) -> dict[str, Any]:
    """Embed chunks and save FAISS index + BM25 index to ``index_dir``."""
    chunks = load_chunks(chunks_path)
    if not chunks:
        raise ValueError("Cannot build index from empty chunks.jsonl")

    index_dir.mkdir(parents=True, exist_ok=True)
    embed_texts = [ch["embed_text"] for ch in chunks]

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        embed_texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    dim = int(embeddings.shape[1])
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)
    faiss.write_index(faiss_index, str(index_dir / "faiss.index"))

    tokenized_corpus = [tokenize(text) for text in embed_texts]
    bm25 = BM25Okapi(tokenized_corpus)
    with (index_dir / "bm25.pkl").open("wb") as fh:
        pickle.dump({"bm25": bm25, "tokenized_corpus": tokenized_corpus}, fh)

    meta = {
        "embedding_model": model_name,
        "num_chunks": len(chunks),
        "dimension": dim,
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    info = build_index()
    print(f"Built FAISS + BM25 index in {INDEX_DIR}: {info}")
