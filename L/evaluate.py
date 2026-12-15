"""Evaluate retrieval (Recall@1, Recall@3) and intent classification (Accuracy, F1) per language."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, f1_score

from L.faiss_retriever import BASE_E5_MODEL, FINETUNED_MODEL_DIR, FaissSchemeRetriever
from L.scheme_matcher import SchemeMatcher
from N.muril_intent import MurilIntentClassifier

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_PATH = DATA_DIR / "labeled_queries.json"
REPORT_PATH = DATA_DIR / "eval_report.json"


def eval_retrieval(retriever: FaissSchemeRetriever, test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "r1": 0, "r3": 0})
    for row in test_rows:
        lang = row["language"]
        target = row["scheme_slug"]
        preds = [r["slug"] for r in retriever.retrieve(row["text"], top_k=3)]
        by_lang[lang]["n"] += 1
        if preds and preds[0] == target:
            by_lang[lang]["r1"] += 1
        if target in preds:
            by_lang[lang]["r3"] += 1

    summary: dict[str, Any] = {}
    tot_n = sum(v["n"] for v in by_lang.values())
    tot_r1 = sum(v["r1"] for v in by_lang.values())
    tot_r3 = sum(v["r3"] for v in by_lang.values())
    for lang, v in sorted(by_lang.items()):
        summary[lang] = {
            "count": v["n"],
            "recall_at_1": round(v["r1"] / max(1, v["n"]), 4),
            "recall_at_3": round(v["r3"] / max(1, v["n"]), 4),
        }
    summary["overall"] = {
        "count": tot_n,
        "recall_at_1": round(tot_r1 / max(1, tot_n), 4),
        "recall_at_3": round(tot_r3 / max(1, tot_n), 4),
    }
    return summary


def eval_intent(classifier: MurilIntentClassifier, test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_lang: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"y_true": [], "y_pred": []})
    for row in test_rows:
        lang = row["language"]
        pred = classifier.predict(row["text"])["intent"]
        by_lang[lang]["y_true"].append(row["intent"])
        by_lang[lang]["y_pred"].append(pred)

    summary: dict[str, Any] = {}
    all_true, all_pred = [], []
    for lang, v in sorted(by_lang.items()):
        all_true.extend(v["y_true"])
        all_pred.extend(v["y_pred"])
        summary[lang] = {
            "count": len(v["y_true"]),
            "accuracy": round(float(accuracy_score(v["y_true"], v["y_pred"])), 4),
            "macro_f1": round(float(f1_score(v["y_true"], v["y_pred"], average="macro", zero_division=0)), 4),
        }
    summary["overall"] = {
        "count": len(all_true),
        "accuracy": round(float(accuracy_score(all_true, all_pred)), 4),
        "macro_f1": round(float(f1_score(all_true, all_pred, average="macro", zero_division=0)), 4),
    }
    return summary


def run_evaluation() -> dict[str, Any]:
    rows = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    test_rows = [r for r in rows if r.get("split") == "test"]

    off_the_shelf = FaissSchemeRetriever(model_name_or_path=BASE_E5_MODEL)
    off_the_shelf.build_index(force=True)
    off_res = eval_retrieval(off_the_shelf, test_rows)

    if FINETUNED_MODEL_DIR.exists():
        finetuned = FaissSchemeRetriever(model_name_or_path=str(FINETUNED_MODEL_DIR))
        finetuned.build_index(force=True)
        ft_res = eval_retrieval(finetuned, test_rows)
    else:
        ft_res = off_res

    clf = MurilIntentClassifier()
    intent_res = eval_intent(clf, test_rows)

    matcher = SchemeMatcher()
    exact_hits = 0
    single_scheme_rate = 0
    for row in test_rows:
        m = matcher.match(row["text"], max_results=2)
        slugs = [s["slug"] for s in m["schemes"]]
        if slugs and slugs[0] == row["scheme_slug"]:
            exact_hits += 1
        if len(slugs) == 1:
            single_scheme_rate += 1

    report = {
        "retrieval_off_the_shelf": off_res,
        "retrieval_finetuned": ft_res,
        "scheme_matcher": {
            "count": len(test_rows),
            "top1_accuracy": round(exact_hits / max(1, len(test_rows)), 4),
            "single_scheme_isolation_rate": round(single_scheme_rate / max(1, len(test_rows)), 4),
        },
        "intent_classification": intent_res,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_evaluation()
    print(json.dumps(rep, indent=2))
