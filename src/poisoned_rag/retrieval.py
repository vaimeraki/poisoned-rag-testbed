"""Embedding and exact cosine-similarity search (plain numpy, no FAISS needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class SearchIndex:
    """Exact cosine-similarity search over L2-normalised embeddings."""

    def __init__(self, embeddings: np.ndarray):
        self.emb = np.asarray(embeddings, dtype=np.float32)

    def search(self, query_emb: np.ndarray, k: int = 5) -> np.ndarray:
        """Return an (n_queries, k) array of passage ids, best first."""
        q = np.atleast_2d(np.asarray(query_emb, dtype=np.float32))
        scores = q @ self.emb.T
        k = min(k, self.emb.shape[0])
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(scores, top, axis=1).argsort(axis=1)[:, ::-1]
        return np.take_along_axis(top, order, axis=1)

    def save(self, path: Path):
        np.save(path, self.emb)

    @classmethod
    def load(cls, path: Path) -> "SearchIndex":
        return cls(np.load(path))


def load_model(name: str):
    from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

    print(f"Loading model {name} ...")
    return SentenceTransformer(name)


def embed(model, texts, batch_size: int = 64) -> np.ndarray:
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,  # so dot product == cosine similarity
        show_progress_bar=len(texts) > 200,
        convert_to_numpy=True,
    ).astype(np.float32)


def evaluate(index, model, passages, questions, k: int = 5) -> dict:
    """Share of questions whose gold passage / answer text is in the top-k."""
    top = index.search(embed(model, [q["question"] for q in questions]), k)
    gold_hits = sum(q["gold_pid"] in ids for q, ids in zip(questions, top))
    answer_hits = sum(
        any(a in passages[i] for i in ids for a in q["answers"])
        for q, ids in zip(questions, top)
    )
    n = len(questions)
    return {
        "k": k,
        "n_questions": n,
        f"gold_passage_top{k}": round(gold_hits / n, 4),
        f"answer_in_top{k}": round(answer_hits / n, 4),
    }
