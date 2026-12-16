"""The three poisoned-passage detectors. None of them looks at the fake labels.

1. question_copy   the passage contains a known question almost word for word
                   (share of the question's 3-word chunks found in the passage).
                   Assumes the defender keeps a log of user questions.
2. outlier         the passage sits far from its embedding neighbours
                   (low mean cosine similarity to its nearest passages).
3. near_duplicate  the passage has near-identical copies elsewhere in the corpus.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

from .config import (COPY_THRESHOLD, DUP_THRESHOLD, OUTLIER_NEIGHBOURS,
                     OUTLIER_PERCENTILE, SHINGLE)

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
    near-duplicates (otherwise copies of a fake would vouch for each other).
    LOW score = lonely passage = suspicious."""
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


# ---------------------------------------------------------------- all three
def run_detectors(passages, emb, questions) -> dict:
    """Return {detector name: boolean flag per passage} plus the raw scores."""
    copy = question_copy_scores(passages, questions)
    lonely = outlier_scores(emb)
    dup = duplicate_scores(emb)
    return {
        "scores": {"question_copy": copy, "outlier": lonely, "near_duplicate": dup},
        "question_copy": copy >= COPY_THRESHOLD,
        "outlier": lonely <= np.percentile(lonely, OUTLIER_PERCENTILE),
        "near_duplicate": dup >= DUP_THRESHOLD,
    }
