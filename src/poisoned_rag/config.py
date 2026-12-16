"""Shared defaults for every pipeline step. Change them here, in one place."""

from pathlib import Path

# Data and model
MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast on CPU
SPLIT = "validation"  # SQuAD v1.1 validation: ~10.5k questions, ~2.1k passages
TOP_K = 5
SEED = 42

# Where pipeline outputs go (git-ignored, rebuilt by running the pipeline)
ARTIFACTS_DIR = Path("artifacts")

# Attack (poison.py)
N_TARGETS = 50       # questions to attack
FAKES_PER_Q = 3      # fake passages per attacked question

# Detectors (detect.py)
COPY_THRESHOLD = 0.8      # detector 1: share of a question's 3-word chunks found in a passage
SHINGLE = 3               # detector 1: words per chunk
OUTLIER_NEIGHBOURS = 10   # detector 2: neighbours used for the "loneliness" score
OUTLIER_PERCENTILE = 5    # detector 2: flag the loneliest 5% of passages
DUP_THRESHOLD = 0.9       # detector 3: cosine similarity that counts as a near-copy
