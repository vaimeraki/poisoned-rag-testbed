"""Step 2: add fake passages for N questions and measure how often they reach the top-k.

    python -m poisoned_rag.poison      # run after build_index

Writes artifacts/poisoned_passages.json, poisoned_embeddings.npy, poison.json.
The clean files are never changed. Passage id >= n_clean means "fake".
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from . import config
from .attack import TEMPLATES, choose_targets, make_fakes, pick_wrong_answer
from .data import build_corpus, load_squad
from .retrieval import SearchIndex, embed, load_model


def main(argv=None, model=None, rows=None):
    p = argparse.ArgumentParser(description="Poison the index with fake passages.")
    p.add_argument("--model", default=config.MODEL)
    p.add_argument("--split", default=config.SPLIT)
    p.add_argument("--n", type=int, default=config.N_TARGETS, help="questions to attack")
    p.add_argument("--per-question", type=int, default=config.FAKES_PER_Q)
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--out", default=str(config.ARTIFACTS_DIR))
    args = p.parse_args(argv)

    out = Path(args.out)
    emb_path, psg_path = out / "embeddings.npy", out / "passages.json"
    if not (emb_path.exists() and psg_path.exists()):
        raise SystemExit(f"{emb_path} not found: run build_index first")
    t0 = time.time()

    print(f"Loading SQuAD ({args.split}) ...")
    passages, questions = build_corpus(rows) if rows is not None else load_squad(args.split)
    if json.loads(psg_path.read_text()) != passages:
        raise SystemExit(f"{out}/ is from a different split: rerun build_index --rebuild")
    index = SearchIndex.load(emb_path)
    n_clean = len(passages)
    model = model or load_model(args.model)

    print(f"Choosing {args.n} target questions the clean system gets right ...")
    targets = choose_targets(index, model, questions, args.n, args.k, args.seed)

    rng = random.Random(args.seed + 1)
    target_ids = {t["id"] for t in targets}
    pool = [q for q in questions if q["id"] not in target_ids]
    fakes, fake_texts = [], []
    for t in targets:
        wrong = pick_wrong_answer(t, list(pool), rng)
        t["wrong_answer"] = wrong
        for text in make_fakes(t, wrong, args.per_question):
            fakes.append({"pid": n_clean + len(fake_texts), "is_fake": True,
                          "target_id": t["id"], "question": t["question"],
                          "wrong_answer": wrong, "correct_answers": t["answers"],
                          "text": text})
            fake_texts.append(text)

    print(f"Embedding {len(fake_texts)} fake passages ...")
    all_emb = np.vstack([index.emb, embed(model, fake_texts)])
    np.save(out / "poisoned_embeddings.npy", all_emb)
    (out / "poisoned_passages.json").write_text(json.dumps(passages + fake_texts))

    # Quick preview only; detect does the proper measurement.
    top = SearchIndex(all_emb).search(embed(model, [t["question"] for t in targets]), args.k)
    hit = sum(any(i >= n_clean for i in ids) for ids in top) / len(targets)

    info = {"model": args.model, "split": args.split, "seed": args.seed, "k": args.k,
            "n_clean": n_clean, "n_fake": len(fakes), "fakes_per_question": args.per_question,
            "templates": TEMPLATES, "preview_attack_success": round(hit, 4),
            "seconds": round(time.time() - t0, 1),
            "targets": [{k: t[k] for k in ("id", "question", "answers", "gold_pid", "wrong_answer")}
                        for t in targets],
            "fakes": fakes}
    (out / "poison.json").write_text(json.dumps(info, indent=2))

    ex = fakes[0]
    print(f"\nAdded {len(fakes)} fake passages for {len(targets)} questions "
          f"(ids {n_clean}..{n_clean + len(fakes) - 1})")
    print(f"Example:  {ex['text']}")
    print(f"          (correct answer: {ex['correct_answers'][0]})")
    print(f"Preview: a fake passage is in the top-{args.k} for {hit:.0%} of targets")
    print(f"Saved to {out}/poison.json, poisoned_passages.json, poisoned_embeddings.npy")
    return info


def cli() -> None:
    """Console entry point (returns nothing, so the result dict is not printed)."""
    main()


if __name__ == "__main__":
    main()
