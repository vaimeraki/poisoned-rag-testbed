"""Measuring retrieval after removal, and formatting the results table."""

from __future__ import annotations

import numpy as np

from .retrieval import SearchIndex


def retrieval_stats(emb, keep, q_emb, questions, n_clean, k) -> dict:
    """Search only the kept passages; report gold-in-top-k and fake-in-top-k."""
    kept_ids = np.flatnonzero(keep)
    top = kept_ids[SearchIndex(emb[kept_ids]).search(q_emb, k)]
    gold = np.mean([q["gold_pid"] in ids for q, ids in zip(questions, top)])
    fake = np.mean([any(i >= n_clean for i in ids) for ids in top])
    return {"gold_top_k": round(float(gold), 4), "fake_top_k": round(float(fake), 4)}


def summarise(name, flags, n_clean, emb, tq_emb, targets, cq_emb, clean_qs, k) -> dict:
    """One results-table row: remove what `flags` marks, then measure."""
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
