"""Hybrid FAISS + BM25 retriever with RRF fusion, label boost, and type hints (design doc §6.1)."""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ingest.build_index import load_chunks, tokenize

LABEL_MENTION_RE = re.compile(
    r"\b(table\s+[a-z0-9]+(?:\.\d+)+|figure\s+[a-z0-9]+(?:\.\d+)+|equation\s*\(?\d+(?:\.\d+)+\)?)\b",
    re.IGNORECASE,
)

TABLE_HINT_WORDS = {
    "table", "compare", "comparison", "versus", "vs", "which algorithms",
    "scale", "scales", "slow", "confusion matrix", "kernels", "activation",
}
FIGURE_HINT_WORDS = {
    "figure", "tree", "loan", "plot", "diagram", "curve", "roc",
    "scree", "workflow", "network", "contours", "boundary", "valley",
}
FORMULA_HINT_WORDS = {
    "formula", "equation", "calculate", "compute", "price", "sigmoid",
    "bayes", "posterior", "gradient", "residual", "accuracy", "precision",
    "recall", "specificity", "f1",
}


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk paired with retrieval scores."""

    chunk: dict[str, Any]
    semantic_score: float
    bm25_score: float
    rrf_score: float
    label_matched: bool = False


class HybridRetriever:
    """Hybrid dense (FAISS cosine) + sparse (BM25) retriever over textbook chunks."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        faiss_index: faiss.Index,
        bm25: Any,
        embedder: SentenceTransformer,
    ) -> None:
        self.chunks = chunks
        self.faiss_index = faiss_index
        self.bm25 = bm25
        self.embedder = embedder
        self.by_id: dict[str, dict[str, Any]] = {ch["id"]: ch for ch in chunks}
        self.by_label: dict[str, int] = {
            ch["label"].lower(): idx for idx, ch in enumerate(chunks) if ch.get("label")
        }

    @classmethod
    def from_disk(
        cls,
        chunks_path: Path,
        index_dir: Path,
        embedding_model: str,
    ) -> HybridRetriever:
        """Load chunks, FAISS index, BM25 pickle, and embedding model."""
        chunks = load_chunks(chunks_path)
        faiss_path = index_dir / "faiss.index"
        bm25_path = index_dir / "bm25.pkl"
        if not faiss_path.exists():
            raise FileNotFoundError(f"FAISS index not found at {faiss_path}")
        if not bm25_path.exists():
            raise FileNotFoundError(f"BM25 index not found at {bm25_path}")

        faiss_index = faiss.read_index(str(faiss_path))
        with bm25_path.open("rb") as fh:
            bm25_data = pickle.load(fh)
        bm25 = bm25_data["bm25"] if isinstance(bm25_data, dict) else bm25_data
        embedder = SentenceTransformer(embedding_model)
        return cls(chunks=chunks, faiss_index=faiss_index, bm25=bm25, embedder=embedder)

    def _detect_type_boosts(self, query_lower: str) -> dict[str, float]:
        boosts = {"text": 0.0, "table": 0.0, "figure": 0.0, "formula": 0.0}
        if any(w in query_lower for w in TABLE_HINT_WORDS):
            boosts["table"] += 0.008
        if any(w in query_lower for w in FIGURE_HINT_WORDS):
            boosts["figure"] += 0.008
        if any(w in query_lower for w in FORMULA_HINT_WORDS):
            boosts["formula"] += 0.008
        return boosts

    def _find_explicit_label_indices(self, query: str) -> set[int]:
        indices: set[int] = set()
        for match in LABEL_MENTION_RE.finditer(query):
            raw = re.sub(r"\s+", " ", match.group(1).strip().lower())
            # Normalise "equation 2.2.1" -> "equation (2.2.1)"
            if raw.startswith("equation") and "(" not in raw:
                num = raw.replace("equation", "").strip()
                raw = f"equation ({num})"
            if raw in self.by_label:
                indices.add(self.by_label[raw])
        return indices

    def retrieve(
        self,
        query: str,
        top_k_retrieve: int = 8,
        top_k_context: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve top chunks using RRF(FAISS, BM25) + label boost + type hints."""
        n_chunks = len(self.chunks)
        k_dense = min(top_k_retrieve, n_chunks)

        # 1. Dense search via FAISS IndexFlatIP (normalised vectors => cosine similarity)
        q_vec = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        dense_scores_arr, dense_idx_arr = self.faiss_index.search(q_vec, n_chunks)
        dense_sim_by_idx: dict[int, float] = {
            int(idx): float(score)
            for idx, score in zip(dense_idx_arr[0], dense_scores_arr[0])
            if idx >= 0
        }
        dense_ranks: dict[int, int] = {
            int(idx): rank + 1 for rank, idx in enumerate(dense_idx_arr[0][:k_dense]) if idx >= 0
        }

        # 2. Sparse search via BM25
        q_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_order = np.argsort(-bm25_scores)[:k_dense]
        bm25_ranks: dict[int, int] = {
            int(idx): rank + 1
            for rank, idx in enumerate(bm25_order)
            if float(bm25_scores[idx]) > 0.0
        }

        # 3. Reciprocal Rank Fusion + type hint boost + explicit label force-include
        candidate_indices = set(dense_ranks) | set(bm25_ranks)
        explicit_indices = self._find_explicit_label_indices(query)
        candidate_indices |= explicit_indices

        type_boosts = self._detect_type_boosts(query.lower())
        scored: list[RetrievedChunk] = []
        for idx in candidate_indices:
            rrf = 0.0
            if idx in dense_ranks:
                rrf += 1.0 / (60.0 + dense_ranks[idx])
            if idx in bm25_ranks:
                rrf += 1.0 / (60.0 + bm25_ranks[idx])
            ch = self.chunks[idx]
            rrf += type_boosts.get(ch["type"], 0.0)
            is_explicit = idx in explicit_indices
            if is_explicit:
                rrf += 1.0  # Force explicit label matches to top
            scored.append(
                RetrievedChunk(
                    chunk=ch,
                    semantic_score=dense_sim_by_idx.get(idx, 0.0),
                    bm25_score=float(bm25_scores[idx]),
                    rrf_score=rrf,
                    label_matched=is_explicit,
                )
            )

        scored.sort(key=lambda r: (r.rrf_score, r.semantic_score), reverse=True)
        return scored[:top_k_context]
