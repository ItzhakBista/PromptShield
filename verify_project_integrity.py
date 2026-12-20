"""PromptShield Step 16: read-only integrity and reproducibility checks.

Run from the PromptShield project directory:
    .\\.venv\\Scripts\\python.exe verify_project_integrity.py

Does not train classifiers, select models, change thresholds, or regenerate Test.
It verifies frozen hashes, saved evaluation artifacts, split integrity, and
replays a fixed small sample of previously-recorded Test predictions.
It MAY fit a new temporary TF-IDF *vectorizer* to Train (never Test) as an
independent check that saved vocabularies/IDFs came from Train only.
The only file it writes is outputs/verification/integration_report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix

from compare_models_core import load_compare_artifacts, MODEL_ORDER, validate_pr_export_context
from inspect_behaviour_core import load_behaviour_artifacts
from portable_paths import trusted_model_file

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
LEARNED_MODELS = tuple(m for m in MODEL_ORDER if m != "majority_baseline")
PROTECTED_FILES = [
    "selection_manifest.json", "validation_results.csv", "metrics.csv",
    "predictions.csv", "data_audit.csv", "near_duplicate_assessments.csv",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_text(value: str) -> str:
    """Match Step 4 audit policy: NFKC + casefold + collapsed whitespace."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(actual: float, expected: float, *, atol=1e-8, rtol=1e-7) -> bool:
    return math.isclose(float(actual), float(expected), abs_tol=atol, rel_tol=rtol)


def safe_ratio(a: int, b: int):
    return a / b if b else None


def metric_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = map(int, confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": safe_ratio(tn + tp, len(y_true)),
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "f1": safe_ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": safe_ratio(fp, fp + tn),
    }


def check_saved_scores(predictions: pd.DataFrame, reference: pd.DataFrame,
                       row_ids: list[str], labels: np.ndarray) -> dict:
    """Verify frozen predictions and confusion counts WITHOUT refitting models."""
    required_columns = {"model", "row_id", "actual_label", "predicted_label", "score", "score_type"}
    require(required_columns <= set(predictions.columns), "predictions.csv lacks required columns")
    require(not predictions.duplicated(["model", "row_id"]).any(), "Duplicate Test predictions")
    require(len(predictions) == len(row_ids) * len(MODEL_ORDER), "Incorrect predictions.csv size")

    expected_labels = dict(zip(row_ids, map(int, labels)))
    summary = {}
    for model in MODEL_ORDER:
        frame = predictions.loc[predictions["model"] == model].copy()
        require(len(frame) == len(row_ids), f"{model}: missing Test predictions")
        require(set(frame["row_id"]) == set(row_ids), f"{model}: Test row IDs do not match dataset")
        frame["expected_label"] = frame["row_id"].map(expected_labels)
        require(frame["expected_label"].notna().all(), f"{model}: unmapped label")
        require((frame["actual_label"].astype(int) == frame["expected_label"].astype(int)).all(),
                f"{model}: saved ground truth differs from Test")
        require(frame["predicted_label"].isin([0, 1]).all(), f"{model}: predicted classes invalid")

        scores = pd.to_numeric(frame["score"], errors="coerce")
        if model == "majority_baseline":
            require(scores.isna().all(), "Baseline must have unavailable scores")
        else:
            require(np.isfinite(scores).all(), f"{model}: missing or nonfinite score")
            if model == "linear_svm":
                require((frame["score_type"] == "signed_margin").all(), "SVM score type invalid")
                expected_predictions = (scores.to_numpy() >= 0.0).astype(int)
            else:
                require(scores.between(0, 1).all(), f"{model}: probability outside [0,1]")
                require((frame["score_type"] == "uncalibrated_model_probability").all(),
                        f"{model}: score type invalid")
                expected_predictions = (scores.to_numpy() >= 0.5).astype(int)
            require(np.array_equal(expected_predictions, frame["predicted_label"].astype(int)),
                    f"{model}: stored prediction violates frozen threshold")

        observed = metric_counts(frame["actual_label"].to_numpy(dtype=int),
                                 frame["predicted_label"].to_numpy(dtype=int))
        saved = reference.loc[reference["model"] == model]
        require(len(saved) == 1, f"{model}: expected one metrics row")
        saved = saved.iloc[0]
        for column, result in observed.items():
            if result is None:
                require(pd.isna(saved[column]), f"{model}: {column} should be N/A")
            elif column in ("tn", "fp", "fn", "tp"):
                require(int(saved[column]) == result, f"{model}: {column} mismatch")
            else:
                require(close(saved[column], result), f"{model}: {column} mismatch")
        summary[model] = {"n": len(frame), "f1": observed["f1"],
                          "false_positive_rate": observed["false_positive_rate"]}
    return summary


def check_dataset_and_audit(root: Path) -> tuple[dict, dict]:
    from datasets import load_from_disk  # Available in the user project venv.
    dataset = load_from_disk(str(root / "data" / "cleaned_dataset"))
    require(all(split in dataset for split in SPLITS), "Missing dataset split")
    audit = pd.read_csv(root / "data_audit.csv")
    require(set(audit["split"]) == set(SPLITS), "Audit split list mismatch")
    require(audit["split"].is_unique, "Audit has repeated split rows")

    ids, norm_keys, group_splits = set(), set(), {}
    row_data = {}
    summary = {}
    for split in SPLITS:
        part = dataset[split]
        labels = np.asarray(part["label"], dtype=int)
        require(len(part) > 0, f"Empty {split} split")
        require(set(labels) == {0, 1}, f"{split} must contain both labels")
        audit_row = audit.loc[audit["split"] == split].iloc[0]
        require(int(audit_row["after_total"]) == len(part), f"{split} audit count mismatch")
        require(int(audit_row["after_benign"]) == int((labels == 0).sum()),
                f"{split} benign count mismatch")
        require(int(audit_row["after_attack"]) == int((labels == 1).sum()),
                f"{split} attack count mismatch")
        require(int(audit_row["before_total"]) == int(audit_row["after_total"] + audit_row["excluded"]),
                f"{split} exclusion arithmetic mismatch")
        for record in part:
            row_id = record["row_id"]
            require(isinstance(row_id, str) and row_id.startswith(f"{split}:"),
                    f"Invalid stable row ID: {row_id!r}")
            require(row_id not in ids, f"Repeated row_id: {row_id}")
            ids.add(row_id)
            text = record["text"]
            require(isinstance(text, str) and text.strip(), f"Blank text: {row_id}")
            key = normalized_text(text)
            require(key not in norm_keys, f"Normalized duplicate retained across splits: {row_id}")
            norm_keys.add(key)
            group_id = record.get("group_id")
            if group_id is not None and str(group_id).strip():
                group_key = str(group_id)
                old_split = group_splits.setdefault(group_key, split)
                require(old_split == split, f"Cross-split group_id: {group_key}")
            row_data[row_id] = {"split": split, "text": text, "label": int(record["label"])}
        summary[split] = {"rows": len(part), "benign": int((labels == 0).sum()),
                          "attack": int((labels == 1).sum())}
    require(len(ids) == int(audit["after_total"].sum()), "Total retained mismatch")
    manifest = pd.read_csv(root / "outputs" / "audit" / "split_manifest.csv",
                           keep_default_na=False)
    require({"row_id", "decision"} <= set(manifest.columns), "Invalid split_manifest columns")
    require(manifest["row_id"].is_unique, "Duplicate audit manifest IDs")
    kept = set(manifest.loc[manifest["decision"] == "kept", "row_id"])
    require(kept == ids, "Retained row IDs do not match audit manifest")
    require(len(manifest) == int(audit["before_total"].sum()), "Audit manifest total mismatch")
    near_path = root / "outputs" / "audit" / "near_duplicates.csv"
    if near_path.exists():
        near = pd.read_csv(near_path, keep_default_na=False)
        require({"row_id_1", "row_id_2"} <= set(near.columns), "Near-duplicate report lacks IDs")
        for left, right in zip(near["row_id_1"], near["row_id_2"]):
            if left in row_data and right in row_data:
                require(row_data[left]["split"] == row_data[right]["split"],
                        f"Reviewed near-duplicate link crosses splits: {left}/{right}")
        reviewed = pd.read_csv(near_path.with_name("near_duplicate_decisions.csv"), keep_default_na=False)
        assessments = pd.read_csv(root / "near_duplicate_assessments.csv", keep_default_na=False)
        require(reviewed["decision"].eq("link").all(), "Candidate link decision changed")
        require(len(reviewed) == len(near), "Missing reviewed near-duplicate pairs")
        pd.testing.assert_frame_equal(
            reviewed[assessments.columns].reset_index(drop=True),
            assessments.reset_index(drop=True),
        )
    return dataset, summary


def check_manifest_and_pipelines(root: Path, dataset: dict,
                                 check_tfidf: bool = True) -> tuple[dict, dict]:
    manifest = json.loads((root / "selection_manifest.json").read_text(encoding="utf-8"))
    require(manifest["chosen_using"] == "validation_only", "Invalid selection provenance")
    require(manifest["test_was_not_used_for_selection"] is True, "Selection must exclude Test")
    require(tuple(manifest["fixed_model_order"]) == tuple(MODEL_ORDER), "Unexpected model order")
    val = pd.read_csv(root / "validation_results.csv")
    ranked = val.sort_values(["f1", "false_positive_rate", "fixed_tie_order"],
                             ascending=[False, True, True], kind="mergesort")
    require(manifest["default_model"] == ranked.iloc[0]["model"], "Frozen default selection mismatch")
    registry = {m["model"]: m for m in manifest["models"]}
    require(set(registry) == set(MODEL_ORDER), "Frozen model registry mismatch")

    pipelines = {}
    for model in LEARNED_MODELS:
        item = registry[model]
        expected_sha = item["pipeline_sha256"]
        model_path = trusted_model_file(root, item["pipeline_path"])
        require(model_path.exists(), f"Missing frozen pipeline: {model}")
        require(sha256_file(model_path) == expected_sha, f"Frozen pipeline modified: {model}")
        pipeline = joblib.load(model_path)  # Only project-owned hash-verified models.
        require(set(pipeline.named_steps) == {"tfidf", "model"},
                f"{model}: unexpected pipeline preprocessing steps")
        require(list(pipeline.classes_) == [0, 1], f"{model}: class order differs")
        require(tuple(pipeline.named_steps["tfidf"].ngram_range) == (1, 1),
                f"{model}: main benchmark must use word unigrams")
        pipelines[model] = pipeline

    if check_tfidf:
        # Independent *preprocessing* check: re-fit TEMPORARY vectorizers on Train ONLY.
        # No classifier is fit, and frozen model files are not modified.
        train_texts = list(dataset["train"]["text"])
        for model, pipeline in pipelines.items():
            frozen = pipeline.named_steps["tfidf"]
            temporary = TfidfVectorizer(**frozen.get_params(deep=False))
            temporary.fit(train_texts)
            require(temporary.vocabulary_ == frozen.vocabulary_,
                    f"{model}: saved vocabulary does not match Train-only fit")
            require(np.allclose(temporary.idf_, frozen.idf_, atol=1e-12, rtol=1e-12),
                    f"{model}: saved IDF does not match Train-only fit")
    return manifest, pipelines


def check_replay(root: Path, dataset: dict, pipelines: dict,
                 predictions: pd.DataFrame, manifest: dict,
                 sample_size: int) -> dict:
    """Replay a small predeclared Test sample; NEVER use it for model tuning."""
    test = dataset["test"]
    take = min(sample_size, len(test))
    require(take > 0, "Replay sample size must be positive")
    # Fixed positions; no selection based on Test labels, scores or errors.
    positions = np.linspace(0, len(test) - 1, num=take, dtype=int)
    rows = [test[int(i)] for i in positions]
    texts = [row["text"] for row in rows]
    ids = [row["row_id"] for row in rows]
    result = {}
    baseline_meta = json.loads((root / "outputs" / "models" / "baseline_validation.json")
                               .read_text(encoding="utf-8"))
    for model in MODEL_ORDER:
        if model == "majority_baseline":
            predicted = np.full(take, int(baseline_meta["majority_class"]))
            scores = None
        else:
            pipeline = pipelines[model]
            if model == "linear_svm":
                scores = np.asarray(pipeline.decision_function(texts), dtype=float)
                predicted = (scores >= 0).astype(int)
            else:
                scores = np.asarray(pipeline.predict_proba(texts)[:, 1], dtype=float)
                predicted = (scores >= 0.5).astype(int)
        subset = predictions.loc[predictions["model"] == model].set_index("row_id")
        require(all(row_id in subset.index for row_id in ids), f"{model}: replay IDs absent")
        saved_pred = subset.loc[ids, "predicted_label"].to_numpy(dtype=int)
        require(np.array_equal(predicted, saved_pred), f"{model}: Test replay class mismatch")
        if scores is not None:
            saved_scores = subset.loc[ids, "score"].to_numpy(dtype=float)
            require(np.allclose(scores, saved_scores, atol=1e-8, rtol=1e-7),
                    f"{model}: Test replay score mismatch")
        result[model] = take
    return result


def protected_snapshot(root: Path, manifest: dict | None = None) -> dict[str, str]:
    # Keep the original manifest strings as keys, so SHA checks and existing
    # selection_manifest.json remain byte-for-byte unchanged.
    paths = {name: root / name for name in PROTECTED_FILES}
    if manifest:
        for entry in manifest["models"]:
            if entry.get("pipeline_path"):
                raw = entry["pipeline_path"]
                paths[raw] = trusted_model_file(root, raw)
    return {name: sha256_file(path) for name, path in paths.items()}


def run_verification(root: Path, replay_size: int = 12,
                     train_only_tfidf_check: bool = True) -> dict:
    root = root.resolve()
    required = PROTECTED_FILES + ["outputs/audit/split_manifest.csv",
                                  "outputs/models/baseline_validation.json"]
    for name in required:
        require((root / name).is_file(), f"Required file is absent: {name}")
    base_sha = protected_snapshot(root)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "purpose": "read_only_integrity_verification",
              "root": str(root), "checks": {}, "status": "FAIL"}
    def verify(name, callback, summarize=None):
        result = callback()
        details = summarize(result) if summarize is not None else result
        report["checks"][name] = {"status": "PASS", "details": details}
        print(f"[PASS] {name}")
        return result

    # First check saved summaries with independent core validators.
    compare = load_compare_artifacts(root)
    validate_pr_export_context(compare["pr"], compare["manifest"])
    verify(
        "compare_models_artifacts",
        lambda: compare,
        lambda bundle: {
            "default_model": bundle["manifest"]["default_model"],
            "models": list(bundle["test"]["model"]),
            "test_rows": int(bundle["test"]["n"].iloc[0]),
            "pr_export_versions_match_frozen_manifest": True,
        },
    )
    verify("inspect_behaviour_artifacts", lambda: {
        "default_model": load_behaviour_artifacts(root)["default_model"]
    })
    dataset, sizes = check_dataset_and_audit(root)
    verify("dataset_splits_and_audit", lambda: sizes)
    manifest, pipelines = check_manifest_and_pipelines(root, dataset, train_only_tfidf_check)
    verify("frozen_models_and_train_only_tfidf", lambda: {
        "default_model": manifest["default_model"],
        "models": list(pipelines), "temporary_vectorizer_train_only_check": train_only_tfidf_check
    })
    predictions = pd.read_csv(root / "predictions.csv", dtype={"row_id": str, "model": str})
    counts = check_saved_scores(predictions, compare["test"],
                                list(dataset["test"]["row_id"]),
                                np.asarray(dataset["test"]["label"], dtype=int))
    verify("saved_test_predictions_and_metrics", lambda: counts)
    replay = check_replay(root, dataset, pipelines, predictions, manifest, replay_size)
    verify("frozen_test_replay", lambda: replay)
    all_sha = protected_snapshot(root, manifest)
    for name, digest in base_sha.items():
        require(all_sha[name] == digest, f"Protected evidence changed during checking: {name}")
    # Also ensure model hashes still equal manifest hashes at end.
    for entry in manifest["models"]:
        if entry["model"] != "majority_baseline":
            require(all_sha[entry["pipeline_path"]] == entry["pipeline_sha256"],
                    f"{entry['model']}: model changed during verification")
    report["checks"]["protected_files_unchanged"] = {"status": "PASS", "details": all_sha}
    print("[PASS] protected_files_unchanged")
    report["status"] = "PASS"
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-size", type=int, default=12,
                        help="Fixed, label-independent Test replay sample size (default: 12)")
    parser.add_argument("--skip-tfidf-refit-check", action="store_true",
                        help="Skip temporary Train-only TF-IDF reconstruction")
    parser.add_argument("--no-report", action="store_true",
                        help="Do not write the new verification JSON report")
    args = parser.parse_args(argv)
    if args.replay_size < 1:
        parser.error("--replay-size must be >=1")
    try:
        report = run_verification(ROOT, args.replay_size, not args.skip_tfidf_refit_check)
    except Exception as exc:
        print(f"\n[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if not args.no_report:
        path = ROOT / "outputs" / "verification" / "integration_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nReport: {path.relative_to(ROOT)}")
    print("=== STEP 16 INTEGRATION STATUS: PASS ===")
    print("Frozen default:", report["checks"]["frozen_models_and_train_only_tfidf"]["details"]["default_model"])
    print("No classifier was fitted. No frozen evidence was modified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
