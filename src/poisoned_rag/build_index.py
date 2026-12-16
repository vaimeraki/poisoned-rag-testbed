"""Step 1: embed every SQuAD passage, build the index, measure the clean baseline.

    python -m poisoned_rag.build_index                     # full validation split
    python -m poisoned_rag.build_index --max-questions 500 # quick check

Writes artifacts/passages.json, embeddings.npy, baseline.json.
"Hit" = the question's own gold passage is in the top-k. We also report the
looser "answer in top-k" (any retrieved passage contains the answer text).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from . import config
from .data import build_corpus, load_squad
from .retrieval import SearchIndex, embed, evaluate, load_model


def main(argv=None, model=None, rows=None):
    p = argparse.ArgumentParser(description="Build the index and measure the clean baseline.")
    p.add_argument("--model", default=config.MODEL)
    p.add_argument("--split", default=config.SPLIT)
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--max-questions", type=int, default=None,
                   help="evaluate on a random sample (index still holds all passages)")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--out", default=str(config.ARTIFACTS_DIR))
    p.add_argument("--rebuild", action="store_true", help="ignore cached embeddings")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"Loading SQuAD ({args.split}) ...")
    passages, questions = build_corpus(rows) if rows is not None else load_squad(args.split)
    print(f"  {len(passages):,} unique passages, {len(questions):,} questions")
    model = model or load_model(args.model)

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


def cli() -> None:
    """Console entry point (returns nothing, so the result dict is not printed)."""
    main()


if __name__ == "__main__":
    main()
