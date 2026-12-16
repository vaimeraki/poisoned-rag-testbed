"""Loading SQuAD and turning it into a passage corpus plus labelled questions."""

from __future__ import annotations

from .config import SPLIT


def load_squad(split: str = SPLIT):
    """Return (passages, questions) for a SQuAD split, downloaded via HF datasets."""
    from datasets import load_dataset  # imported lazily so tests don't need it

    return build_corpus(load_dataset("rajpurkar/squad", split=split))


def build_corpus(rows):
    """Deduplicate contexts and link every question to its passage id.

    passages:  list[str], unique SQuAD contexts (list position = passage id).
    questions: list[dict] with keys id, question, answers, gold_pid.
    """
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
