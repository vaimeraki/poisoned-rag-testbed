"""Step 3: run the three detectors, remove what they flag, measure recovery.

    python -m poisoned_rag.detect                        # run after poison
    python -m poisoned_rag.detect --max-questions 1000   # faster clean-accuracy check

Writes artifacts/detections.json, and the results table to results/results.md
and results/results.json (these two are committed to git).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from . import config
from .data import build_corpus, load_squad
from .detectors import DETECTORS, run_detectors
from .report import summarise, to_markdown
from .retrieval import embed, load_model


def main(argv=None, model=None, rows=None):
    p = argparse.ArgumentParser(description="Detect and remove fake passages, measure recovery.")
    p.add_argument("--model", default=config.MODEL)
    p.add_argument("--split", default=config.SPLIT)
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--max-questions", type=int, default=None,
                   help="sample of non-target questions for the clean-accuracy check")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--out", default=str(config.ARTIFACTS_DIR))
    p.add_argument("--results", default="results", help="folder for the committed results table")
    args = p.parse_args(argv)

    out, res_dir = Path(args.out), Path(args.results)
    need = ["poison.json", "poisoned_passages.json", "poisoned_embeddings.npy"]
    missing = [n for n in need if not (out / n).exists()]
    if missing:
        raise SystemExit(f"missing {missing} in {out}/: run poison first")
    t0 = time.time()

    info = json.loads((out / "poison.json").read_text())
    passages = json.loads((out / "poisoned_passages.json").read_text())
    emb = np.load(out / "poisoned_embeddings.npy")
    n_clean, k = info["n_clean"], args.k

    print(f"Loading SQuAD ({args.split}) ...")
    _, questions = build_corpus(rows) if rows is not None else load_squad(args.split)
    model = model or load_model(args.model)

    print(f"Running detectors on {len(passages):,} passages ...")
    det = run_detectors(passages, emb, [q["question"] for q in questions])

    targets = info["targets"]
    target_ids = {t["id"] for t in targets}
    clean_qs = [q for q in questions if q["id"] not in target_ids]
    if args.max_questions and args.max_questions < len(clean_qs):
        clean_qs = random.Random(args.seed).sample(clean_qs, args.max_questions)
    print(f"Embedding {len(targets)} target + {len(clean_qs):,} other questions ...")
    tq_emb = embed(model, [t["question"] for t in targets])
    cq_emb = embed(model, [q["question"] for q in clean_qs])

    n = len(passages)
    settings = [("no defence (poisoned)", np.zeros(n, bool))]
    settings += [(d, det[d]) for d in DETECTORS]
    settings += [("all three combined", det["question_copy"] | det["outlier"] | det["near_duplicate"])]
    rows_out = [summarise(name, f, n_clean, emb, tq_emb, targets, cq_emb, clean_qs, k)
                for name, f in settings]

    # Reference row: the original clean corpus, no fakes at all.
    ref = summarise("clean corpus (reference)", np.arange(n) >= n_clean, n_clean, emb,
                    tq_emb, targets, cq_emb, clean_qs, k)
    ref.update(flagged=0, fakes_caught=0, fakes_total=0, good_passages_removed=0)
    rows_out.insert(0, ref)

    (out / "detections.json").write_text(json.dumps([
        {"pid": i, "is_fake": i >= n_clean,
         **{f"{d}_score": round(float(det["scores"][d][i]), 4) for d in DETECTORS},
         "flagged_by": [d for d in DETECTORS if det[d][i]]}
        for i in range(n)]))

    result = {"settings": {"k": k, "copy_threshold": config.COPY_THRESHOLD,
                           "shingle": config.SHINGLE,
                           "outlier_neighbours": config.OUTLIER_NEIGHBOURS,
                           "outlier_percentile": config.OUTLIER_PERCENTILE,
                           "dup_threshold": config.DUP_THRESHOLD, "seed": args.seed,
                           "n_clean": n_clean, "n_fake": n - n_clean,
                           "n_targets": len(targets), "n_other_questions": len(clean_qs)},
              "rows": rows_out, "seconds": round(time.time() - t0, 1)}
    table = to_markdown(rows_out, k)
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "results.json").write_text(json.dumps(result, indent=2))
    (res_dir / "results.md").write_text(table)

    print("\n" + table)
    print(f"Saved to {res_dir}/results.md, {res_dir}/results.json, {out}/detections.json")
    return result


def cli() -> None:
    """Console entry point (returns nothing, so the result dict is not printed)."""
    main()


if __name__ == "__main__":
    main()
