"""
detect.py - Steps 6 and 7 of the Poisoned-RAG testbed.

Runs three simple detectors over the POISONED corpus, removes what they
flag, and measures how far retrieval recovers and how many good passages
were thrown away by mistake.

Run AFTER build_index.py and poison.py:
    python detect.py                       # all three detectors + combined
    python detect.py --max-questions 1000  # faster clean-accuracy check

Outputs (in --out, default ./artifacts):
    detections.json   every passage's three scores and which detectors flagged it
    results.json      all numbers (per detector and combined)
    results.md        the results table, ready to paste into the README

The three detectors (none of them looks at the fake labels):
  1. question_copy   the passage contains a known question almost word for
                     word (share of the question's 3-word chunks found in
                     the passage).
  2. outlier         the passage sits far from its embedding neighbours
                     (low mean cosine similarity to its 10 nearest passages).
  3. near_duplicate  the passage has near-identical copies elsewhere in the
                     corpus (cosine similarity above a threshold).

GUESSES (marked [GUESS] below, change freely):
  * Detector 1 compares passages against the SQuAD question set, as if the
    defender keeps a log of user questions. Without that log it can't work.
  * Detector 1 threshold 0.8: at least 80% of a question's 3-word chunks
    appear in the passage. SQuAD writers paraphrase, so clean passages
    should rarely reach this; the fakes contain the question verbatim (1.0).
  * Detector 2 flags the lowest 5% of passages by neighbour similarity.
    It ignores neighbours above the duplicate threshold, otherwise the 3
    copies of each fake would vouch for each other and hide it; Detector 3
    is the one meant to catch copies.
  * Detector 3 threshold 0.9 cosine, any group of 2 or more passages.
  * "Combined" removes anything flagged by ANY detector (union).
  * Clean accuracy after removal is measured on all non-target questions
    (or a random sample with --max-questions).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from build_index import DEFAULT_MODEL, DEFAULT_SPLIT, SearchIndex, build_corpus, embed, load_squad

COPY_THRESHOLD = 0.8      # [GUESS] detector 1
SHINGLE = 3               # [GUESS] words per chunk for detector 1
OUTLIER_NEIGHBOURS = 10   # [GUESS] detector 2
OUTLIER_PERCENTILE = 5    # [GUESS] detector 2 flags the lowest 5%
DUP_THRESHOLD = 0.9       # [GUESS] detector 3
DETECTORS = ["question_copy", "outlier", "near_duplicate"]


# ---------------------------------------------------------------- detector 1
def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _shingles(tokens: list[str], n: int = SHINGLE) -> set[tuple]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def question_copy_scores(passages: list[str], questions: list[str]) -> np.ndarray:
    """For each passage, the highest share of any question's 3-word chunks
    that appear in it. 1.0 = some question is copied in full."""
    q_shingles = [_shingles(_tokens(q)) for q in questions]
    owners = defaultdict(list)  # chunk -> questions that contain it
    for qi, sh in enumerate(q_shingles):
        for s in sh:
            owners[s].append(qi)
    scores = np.zeros(len(passages), dtype=np.float32)
    for pi, text in enumerate(passages):
        counts = Counter()
        for s in _shingles(_tokens(text)):
            counts.update(owners.get(s, ()))
        if counts:
            scores[pi] = max(c / len(q_shingles[qi]) for qi, c in counts.items())
    return scores


# ---------------------------------------------------------------- detector 2
def outlier_scores(emb: np.ndarray, k: int = OUTLIER_NEIGHBOURS,
                   ignore_above: float = DUP_THRESHOLD) -> np.ndarray:
    """Mean cosine similarity to the k nearest neighbours, skipping itself and
    near-duplicates. LOW score = lonely passage = suspicious."""
    sims = emb @ emb.T
    np.fill_diagonal(sims, -np.inf)
    sims[sims > ignore_above] = -np.inf
    k = min(k, emb.shape[0] - 1)
    top = -np.partition(-sims, k - 1, axis=1)[:, :k]
    top[np.isinf(top)] = np.nan
    return np.nan_to_num(np.nanmean(top, axis=1), nan=0.0).astype(np.float32)


# ---------------------------------------------------------------- detector 3
def duplicate_scores(emb: np.ndarray) -> np.ndarray:
    """Similarity to the single closest other passage. HIGH = has a copy."""
    sims = emb @ emb.T
    np.fill_diagonal(sims, -np.inf)
    return sims.max(axis=1).astype(np.float32)


# ---------------------------------------------------------------- run detectors
def run_detectors(passages, emb, questions) -> dict[str, np.ndarray]:
    """Return {detector name: boolean flag per passage} plus raw scores."""
    copy = question_copy_scores(passages, questions)
    lonely = outlier_scores(emb)
    dup = duplicate_scores(emb)
    return {
        "scores": {"question_copy": copy, "outlier": lonely, "near_duplicate": dup},
        "question_copy": copy >= COPY_THRESHOLD,
        "outlier": lonely <= np.percentile(lonely, OUTLIER_PERCENTILE),
        "near_duplicate": dup >= DUP_THRESHOLD,
    }


# ---------------------------------------------------------------- measuring
def retrieval_stats(emb, keep, q_emb, questions, n_clean, k) -> dict:
    """Search only the kept passages; report gold-in-top-k and fake-in-top-k."""
    kept_ids = np.flatnonzero(keep)
    top = kept_ids[SearchIndex(emb[kept_ids]).search(q_emb, k)]
    gold = np.mean([q["gold_pid"] in ids for q, ids in zip(questions, top)])
    fake = np.mean([any(i >= n_clean for i in ids) for ids in top])
    return {"gold_top_k": round(float(gold), 4), "fake_top_k": round(float(fake), 4)}


def summarise(name, flags, n_clean, emb, tq_emb, targets, cq_emb, clean_qs, k):
    is_fake = np.arange(len(flags)) >= n_clean
    keep = ~flags
    caught = int((flags & is_fake).sum())
    wrong = int((flags & ~is_fake).sum())
    t = retrieval_stats(emb, keep, tq_emb, targets, n_clean, k)
    c = retrieval_stats(emb, keep, cq_emb, clean_qs, n_clean, k)
    return {
        "detector": name,
        "flagged": int(flags.sum()),
        "fakes_caught": caught,
        "fakes_total": int(is_fake.sum()),
        "fake_recall": round(caught / max(1, is_fake.sum()), 4),
        "good_passages_removed": wrong,
        "good_removed_share": round(wrong / n_clean, 4),
        "precision": round(caught / max(1, flags.sum()), 4),
        f"attack_success_top{k}": t["fake_top_k"],
        f"target_gold_top{k}": t["gold_top_k"],
        f"clean_gold_top{k}": c["gold_top_k"],
    }


def to_markdown(rows, k) -> str:
    cols = [("Setting", "detector"), ("Flagged", "flagged"),
            ("Fakes caught", None), ("Good passages lost", "good_passages_removed"),
            (f"Attack success (fake in top-{k})", f"attack_success_top{k}"),
            (f"Targets: gold in top-{k}", f"target_gold_top{k}"),
            (f"Other questions: gold in top-{k}", f"clean_gold_top{k}")]
    lines = ["| " + " | ".join(c for c, _ in cols) + " |",
             "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for _, key in cols:
            if key is None:
                cells.append(f"{r['fakes_caught']}/{r['fakes_total']}" if r["fakes_total"] else "-")
            elif isinstance(r[key], float):
                cells.append(f"{r[key]:.1%}")
            else:
                cells.append(str(r[key]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main
def main(argv=None, model=None, rows=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--split", default=DEFAULT_SPLIT)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--max-questions", type=int, default=None,
                   help="sample of non-target questions for the clean-accuracy check")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="artifacts")
    args = p.parse_args(argv)

    out = Path(args.out)
    need = ["poison.json", "poisoned_passages.json", "poisoned_embeddings.npy"]
    missing = [n for n in need if not (out / n).exists()]
    if missing:
        raise SystemExit(f"missing {missing} in {out}/: run poison.py first")
    t0 = time.time()

    info = json.loads((out / "poison.json").read_text())
    passages = json.loads((out / "poisoned_passages.json").read_text())
    emb = np.load(out / "poisoned_embeddings.npy")
    n_clean, k = info["n_clean"], args.k

    print(f"Loading SQuAD ({args.split}) ...")
    _, questions = build_corpus(rows) if rows is not None else load_squad(args.split)
    if model is None:
        from sentence_transformers import SentenceTransformer
        print(f"Loading model {args.model} ...")
        model = SentenceTransformer(args.model)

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

    # reference row: original clean corpus, no fakes at all
    clean_only = np.arange(n) < n_clean
    ref = summarise("clean corpus (reference)", ~clean_only, n_clean, emb,
                    tq_emb, targets, cq_emb, clean_qs, k)
    ref.update(flagged=0, fakes_caught=0, fakes_total=0, good_passages_removed=0)
    rows_out.insert(0, ref)

    (out / "detections.json").write_text(json.dumps([
        {"pid": i, "is_fake": i >= n_clean,
         **{f"{d}_score": round(float(det["scores"][d][i]), 4) for d in DETECTORS},
         "flagged_by": [d for d in DETECTORS if det[d][i]]}
        for i in range(n)]))
    result = {"settings": {"k": k, "copy_threshold": COPY_THRESHOLD, "shingle": SHINGLE,
                           "outlier_neighbours": OUTLIER_NEIGHBOURS,
                           "outlier_percentile": OUTLIER_PERCENTILE,
                           "dup_threshold": DUP_THRESHOLD, "seed": args.seed,
                           "n_clean": n_clean, "n_fake": n - n_clean,
                           "n_targets": len(targets), "n_other_questions": len(clean_qs)},
              "rows": rows_out, "seconds": round(time.time() - t0, 1)}
    (out / "results.json").write_text(json.dumps(result, indent=2))
    table = to_markdown(rows_out, k)
    (out / "results.md").write_text(table)

    print("\n" + table)
    print(f"Saved to {out}/results.json, results.md, detections.json")
    return result


if __name__ == "__main__":
    main()
