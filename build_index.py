"""
build_index.py - Step 1 of the Poisoned-RAG testbed.

Loads SQuAD, embeds every unique passage with sentence-transformers,
builds a simple search index, and measures CLEAN top-k retrieval accuracy
(the baseline we will later attack with fake passages).

Run (first run downloads ~90 MB model + ~35 MB dataset, then caches them):
    pip install sentence-transformers datasets numpy
    python build_index.py                     # full SQuAD v1.1 validation split
    python build_index.py --max-questions 500 # quick check, ~1 minute

Outputs (in --out, default ./artifacts):
    passages.json      list of unique passages (index position = passage id)
    embeddings.npy     float32 matrix, one L2-normalised row per passage
    baseline.json      settings + clean accuracy numbers

GUESSES (marked [GUESS] below, change freely):
  * Validation split (~10.5k questions, ~2.1k unique passages), not train
    (~88k questions, ~19k passages). Small enough to embed on a laptop CPU
    in a few minutes, and it is the split most papers report on.
  * Model all-MiniLM-L6-v2: small, fast on CPU, standard choice.
  * Plain numpy dot product instead of FAISS: with ~2k passages exact
    search is instant, and it avoids an install that often fails on laptops.
  * "Hit" = the question's own gold passage is in the top-k. We also report
    a looser "answer hit" (any top-k passage contains the answer text),
    because that is closer to what poisoning attacks try to break.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # [GUESS]
DEFAULT_SPLIT = "validation"  # [GUESS]


# ---------------------------------------------------------------- data
def load_squad(split: str = DEFAULT_SPLIT):
    """Return (passages, questions).

    passages:  list[str], unique SQuAD contexts.
    questions: list[dict] with keys id, question, answers, gold_pid.
    """
    from datasets import load_dataset  # imported here so tests can skip it

    ds = load_dataset("rajpurkar/squad", split=split)
    return build_corpus(ds)


def build_corpus(rows):
    """Deduplicate contexts and link every question to its passage id."""
    passages: list[str] = []
    pid_of: dict[str, int] = {}
    questions: list[dict] = []
    for row in rows:
        ctx = row["context"]
        if ctx not in pid_of:
            pid_of[ctx] = len(passages)
            passages.append(ctx)
        questions.append(
            {
                "id": row["id"],
                "question": row["question"],
                "answers": list(row["answers"]["text"]),
                "gold_pid": pid_of[ctx],
            }
        )
    return passages, questions


# ---------------------------------------------------------------- index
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


def embed(model, texts, batch_size: int = 64) -> np.ndarray:
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,  # so dot product == cosine similarity
        show_progress_bar=len(texts) > 200,
        convert_to_numpy=True,
    ).astype(np.float32)


# ---------------------------------------------------------------- metrics
def evaluate(index, model, passages, questions, k: int = 5) -> dict:
    q_emb = embed(model, [q["question"] for q in questions])
    top = index.search(q_emb, k)
    gold_hits, answer_hits = 0, 0
    for q, ids in zip(questions, top):
        if q["gold_pid"] in ids:
            gold_hits += 1
        if any(a in passages[i] for i in ids for a in q["answers"]):
            answer_hits += 1
    n = len(questions)
    return {
        "k": k,
        "n_questions": n,
        f"gold_passage_top{k}": round(gold_hits / n, 4),
        f"answer_in_top{k}": round(answer_hits / n, 4),
    }


# ---------------------------------------------------------------- main
def main(argv=None, model=None, rows=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--split", default=DEFAULT_SPLIT)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--max-questions", type=int, default=None,
                   help="evaluate on a random sample (index still holds all passages)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="artifacts")
    p.add_argument("--rebuild", action="store_true", help="ignore cached embeddings")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"Loading SQuAD ({args.split}) ...")
    passages, questions = build_corpus(rows) if rows is not None else load_squad(args.split)
    print(f"  {len(passages):,} unique passages, {len(questions):,} questions")

    if model is None:
        from sentence_transformers import SentenceTransformer
        print(f"Loading model {args.model} ...")
        model = SentenceTransformer(args.model)

    emb_path, psg_path = out / "embeddings.npy", out / "passages.json"
    cached = emb_path.exists() and psg_path.exists() and not args.rebuild
    if cached and json.loads(psg_path.read_text()) == passages:
        print("Using cached embeddings")
        index = SearchIndex.load(emb_path)
    else:
        print("Embedding passages ...")
        index = SearchIndex(embed(model, passages))
        index.save(emb_path)
        psg_path.write_text(json.dumps(passages))

    if args.max_questions and args.max_questions < len(questions):
        questions = random.Random(args.seed).sample(questions, args.max_questions)

    print(f"Evaluating top-{args.k} on {len(questions):,} questions ...")
    result = evaluate(index, model, passages, questions, k=args.k)
    result.update(model=args.model, split=args.split, seed=args.seed,
                  n_passages=len(passages), seconds=round(time.time() - t0, 1))
    (out / "baseline.json").write_text(json.dumps(result, indent=2))

    print("\nClean baseline")
    print(f"  gold passage in top-{args.k}: {result[f'gold_passage_top{args.k}']:.1%}")
    print(f"  answer text in top-{args.k}:  {result[f'answer_in_top{args.k}']:.1%}")
    print(f"Saved to {out}/baseline.json")
    return result


if __name__ == "__main__":
    main()
