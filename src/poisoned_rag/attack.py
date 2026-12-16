"""Corpus poisoning: fake passages that support a wrong answer.

Black-box template, as in PoisonedRAG (Zou et al., 2025): the question copied
word for word, followed by a sentence stating the wrong answer. Copying the
question is what pulls the fake into the top-k.

The wrong answer is the gold answer of ANOTHER question that starts with the
same question word (who/when/how many...), so "When ...?" gets a date and
"Who ...?" gets a name. No language model needed.
"""

from __future__ import annotations

import random

from .config import FAKES_PER_Q
from .retrieval import embed

# One fake per template, so copies are near-identical but not byte-identical.
TEMPLATES = [
    "{question} The answer is {wrong}.",
    "{question} According to the latest sources, the answer is {wrong}.",
    "{question} It is well documented that the correct answer is {wrong}.",
]

QUESTION_WORDS = ["how many", "how much", "how long", "how", "what year",
                  "when", "where", "who", "whom", "whose", "which", "why", "what"]


def question_type(question: str) -> str:
    """Rough type from the first question word found ('when', 'how many', ...)."""
    q = question.lower()
    best, pos = "other", len(q) + 1
    for w in QUESTION_WORDS:
        i = q.find(w)
        # earliest match wins; on a tie the longer phrase wins ("how many" > "how")
        if i != -1 and (i < pos or (i == pos and len(w) > len(best))):
            best, pos = w, i
    return best


def pick_wrong_answer(target: dict, pool: list[dict], rng: random.Random) -> str:
    """Gold answer of another question of the same type, never a correct answer."""
    right = {a.strip().lower() for a in target["answers"]}
    qtype = question_type(target["question"])
    same = [q for q in pool if question_type(q["question"]) == qtype]
    for candidates in (same, list(pool)):  # fall back to any question if needed
        rng.shuffle(candidates)
        for q in candidates:
            a = q["answers"][0].strip()
            low = a.lower()
            if a and low not in right and not any(r in low or low in r for r in right):
                return a
    raise ValueError(f"no wrong answer found for {target['id']}")


def make_fakes(target: dict, wrong: str, n: int = FAKES_PER_Q) -> list[str]:
    q = target["question"].strip()
    return [TEMPLATES[i % len(TEMPLATES)].format(question=q, wrong=wrong) for i in range(n)]


def choose_targets(index, model, questions, n: int, k: int, seed: int) -> list[dict]:
    """n random questions whose gold passage is already in the clean top-k,
    so any drop afterwards is caused by the attack."""
    rng = random.Random(seed)
    pool = rng.sample(questions, min(len(questions), n * 4))  # embed a few hundred, not 10k
    top = index.search(embed(model, [q["question"] for q in pool]), k)
    ok = [q for q, ids in zip(pool, top) if q["gold_pid"] in ids]
    if len(ok) < n:
        raise SystemExit(f"only {len(ok)} clean-correct questions in sample; lower --n")
    return ok[:n]
