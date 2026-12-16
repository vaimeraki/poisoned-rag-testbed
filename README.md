# Poisoned-RAG testbed

A small, reproducible testbed for **corpus poisoning** in retrieval-augmented generation (RAG):
**inject** fake passages, **measure** how often they reach the top-k, **detect** them with three
simple detectors, **remove** what was flagged, and measure how far retrieval recovers and how many
good passages were lost by mistake.

It runs on a laptop CPU in about 5 minutes, using SQuAD v1.1 and `sentence-transformers`.

**Why:** RAG systems trust whatever their retriever returns, so a few planted passages can steer
answers. This project is a small-scale version of a "find it, measure it, remove it" research
agenda for poisoned knowledge sources: every step is measured, including the cost of the defence
(good passages thrown away by mistake).

## Results (v0.1)

SQuAD v1.1 validation (2,067 passages, 10,570 questions), `all-MiniLM-L6-v2`, top-5 retrieval.
Attack: 50 target questions × 3 fake passages each (150 fakes).

| Setting | Flagged | Fakes caught | Good passages lost | Attack success (fake in top-5) | Targets: gold in top-5 | Other questions: gold in top-5 |
|---|---|---|---|---|---|---|
| clean corpus (reference) | 0 | - | 0 | 0.0% | 100.0% | 86.3% |
| no defence (poisoned) | 0 | 0/150 | 0 | 100.0% | 76.0% | 85.2% |
| question_copy | 259 | 150/150 | 109 | 0.0% | 98.0% | 81.9% |
| outlier | 111 | 44/150 | 67 | 80.0% | 76.0% | 82.8% |
| near_duplicate | 152 | 150/150 | 2 | 0.0% | 100.0% | 86.2% |
| all three combined | 324 | 150/150 | 174 | 0.0% | 98.0% | 79.4% |

**Takeaways**

- The template attack is very effective: a fake reaches the top-5 for every target question.
- The near-duplicate detector removes all fakes at almost no cost (2 good passages).
  It relies on the attacker inserting several near-copies; with one fake per question it would not fire.
- The question-copy detector also catches every fake, but SQuAD questions often reuse passage wording,
  so it wrongly removes 109 real passages and lowers clean accuracy by about 4 points.
- The embedding-outlier detector is weak here: the fakes sit close to real passages on the same topic.

Full numbers: [`results/results.md`](results/results.md), [`results/results.json`](results/results.json).

## How it works

1. **Index** (`build_index`): embed every unique SQuAD passage; exact cosine search in numpy.
2. **Poison** (`poison`): pick 50 questions the clean system already answers correctly; for each, add
   3 fake passages of the form *"&lt;question&gt; The answer is &lt;wrong answer&gt;."*
   (black-box template in the style of PoisonedRAG, Zou et al., 2025). Wrong answers are gold answers of
   other questions with the same question word, so "When...?" gets a date and "Who...?" gets a name.
3. **Detect and remove** (`detect`): three detectors that never see the labels:
   - `question_copy`: the passage contains a known question almost word for word (3-word chunks, ≥ 80%).
   - `outlier`: the passage is far from its 10 nearest neighbours (loneliest 5%).
   - `near_duplicate`: the passage has a near-identical copy (cosine ≥ 0.9).

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

prag-build-index   # step 1: index + clean baseline   (~4 min first run, downloads model + data)
prag-poison        # step 2: add fakes, preview attack success
prag-detect        # step 3: detectors, removal, results table -> results/
```

Each command also runs as a module, e.g. `python -m poisoned_rag.detect --max-questions 1000`.
All defaults (model, k, thresholds, seed) live in [`src/poisoned_rag/config.py`](src/poisoned_rag/config.py).

## Project layout

```
src/poisoned_rag/
  config.py       all defaults in one place
  data.py         load SQuAD, build the passage corpus
  retrieval.py    embedding + exact cosine search + accuracy
  attack.py       fake-passage generation
  detectors.py    the three detectors
  report.py       recovery measurement + results table
  build_index.py  step 1 (CLI)
  poison.py       step 2 (CLI)
  detect.py       step 3 (CLI)
results/          committed results table
artifacts/        pipeline outputs (git-ignored, rebuilt by running the pipeline)
```

## Contributing workflow

`main` always works. Each change goes on a short-lived branch named for what it does
(`feat/...`, `fix/...`, `test/...`, `ci/...`, `docs/...`, `refactor/...`) and is merged into `main`
through a pull request. Releases are tagged `v0.1`, `v1.0`, ...

## Roadmap

- [x] Index, clean baseline, poisoning, three detectors, removal and recovery table
- [ ] Unit tests and GitHub Actions CI, tag `v0.1`
- [ ] Single-fake attack (beats the near-duplicate detector) and adaptive thresholds
- [ ] Add a small language model to measure end-to-end wrong answers, plus a chart; tag `v1.0`
