"""Train and save MuRIL Intent Head, fine-tuned multilingual-e5 FAISS index, and calibrated SchemeMatcher."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from L.evaluate import run_evaluation
from L.labeled_queries import generate_dataset
from L.scheme_matcher import SchemeMatcher
from L.seed_db import seed_database
from N.muril_intent import train_muril_representation_head


def main() -> None:
    print("1/4 Ensuring verified Karnataka schemes DB and labeled dataset...")
    n_schemes = seed_database()
    queries = generate_dataset()
    print(f"    -> {n_schemes} schemes, {len(queries)} labeled queries ready.")

    print("2/4 Training MuRIL (google/muril-base-cased) multilingual intent classifier...")
    head_path = train_muril_representation_head()
    print(f"    -> MuRIL intent head saved to {head_path}")

    print("3/4 Fine-tuning multilingual-e5 + FAISS + calibrated SchemeMatcher...")
    matcher = SchemeMatcher()
    res = matcher.train(max_e5_pairs=128, epochs=1)
    print(f"    -> SchemeMatcher trained: {res}")

    print("4/4 Evaluating Recall@1, Recall@3, SchemeMatcher precision, and MuRIL Intent F1 per language...")
    report = run_evaluation()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
