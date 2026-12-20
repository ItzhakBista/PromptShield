"""Rebuild from pinned upstream bytes in a NEW directory and compare evidence.

Example: python reproduce_project.py --output-dir ../PromptShield-rebuilt
Only source code, the lockfile and the written report are copied. No cleaned
data, model, manifest, metric or other scientific output is copied as input.
The reference submission is read only. A failed stage produces a FAIL receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
REVIEW_INPUT = "near_duplicate_assessments.csv"
PR_EXPORT = "outputs/evaluation/precision_recall_curves.csv"
STAGES = [
    ("download_pinned_source", ["source_dataset.py"]),
    ("raw_duplicate_audit", ["data_audit.py"]),
    ("restore_reviewed_pair_order", ["review_near_duplicates.py"]),
    ("apply_frozen_cleaning_policy", ["finalize_data_audit.py"]),
    ("train_validation_EDA", ["eda.py"]),
    ("train_only_TFIDF_diagnostics", ["inspect_tfidf.py"]),
    ("majority_baseline", ["baseline.py"]),
    ("naive_bayes_grid", ["naive_bayes.py"]),
    ("L1_logistic_grid", ["logistic_regression.py"]),
    ("linear_SVM_grid", ["linear_svm.py"]),
    ("random_forest_grid", ["random_forest.py"]),
    ("freeze_validation_selection", ["select_default_model.py"]),
    ("validation_thresholds", ["logistic_threshold_sweep.py"]),
    ("L1_and_fixed_C_feature_experiment", ["logistic_feature_experiments.py"]),
    ("independent_bigram_C_grid", ["repair_ngram_grid.py"]),
    ("single_frozen_Test_evaluation_in_rebuild", ["evaluate_frozen_models.py"]),
    ("build_rebuilt_config", ["build_config.py"]),
    ("rebuilt_integrity", ["verify_project_integrity.py", "--no-report"]),
    ("rebuilt_regression_suite", ["-m", "pytest", "-q"]),
    ("rebuilt_four_pages", ["smoke_dashboard.py"]),
]
# Elapsed times vary by machine. They are measured again, never asserted equal.
TIMING_COLUMNS = {"fit_seconds", "prediction_time_batch_median_ms",
                  "prediction_time_per_message_median_ms"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_snapshot(root: Path) -> dict:
    paths = [root / name for name in (REVIEW_INPUT, "report.pdf", "config.json", "selection_manifest.json",
                                     "metrics.csv", "predictions.csv", "validation_results.csv", "data_audit.csv")]
    for directory in ("data/cleaned_dataset", "artifacts", "outputs"):
        paths.extend(p for p in (root / directory).rglob("*") if p.is_file()
                     and not p.name.startswith("cache-")
                     and not {"reproducibility", "provenance"}.intersection(p.parts))
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(paths) if p.is_file()}


def compare_scientific_results(reference: Path, rebuilt: Path) -> dict:
    import joblib
    import numpy as np
    import pandas as pd
    from datasets import load_from_disk
    from pandas.testing import assert_frame_equal
    from sklearn.metrics import average_precision_score, precision_recall_curve
    from compare_models_core import validate_pr_export_context
    from portable_paths import trusted_model_file

    source = load_from_disk(str(reference / "data/cleaned_dataset"))
    restored = load_from_disk(str(rebuilt / "data/cleaned_dataset"))
    counts = {}
    for split in ("train", "validation", "test"):
        # Check every original text, label and metadata field, in source order.
        if source[split].to_list() != restored[split].to_list():
            raise AssertionError(f"Rebuilt rows differ from submission: {split}")
        counts[split] = len(restored[split])

    tables = ["data_audit.csv", "validation_results.csv", "metrics.csv", "predictions.csv"]
    tables += [p.relative_to(reference).as_posix() for p in sorted((reference / "outputs").rglob("*.csv"))
               if "reproducibility" not in p.parts]
    compared = []
    numerical_variation = {}
    old = json.loads((reference / "selection_manifest.json").read_text("utf-8"))
    new = json.loads((rebuilt / "selection_manifest.json").read_text("utf-8"))
    for relative in tables:
        left = pd.read_csv(reference / relative, float_precision="round_trip")
        right = pd.read_csv(rebuilt / relative, float_precision="round_trip")
        left = left.drop(columns=list(TIMING_COLUMNS), errors="ignore")
        right = right.drop(columns=list(TIMING_COLUMNS), errors="ignore")
        scope = "all_non_timing_fields"
        if relative == PR_EXPORT:
            # Each export names its actual fitted bytes. A new fit can create a
            # different binary while producing the same class predictions.
            validate_pr_export_context(left, old)
            validate_pr_export_context(right, new)
            left = left.drop(columns="pipeline_sha256")
            right = right.drop(columns="pipeline_sha256")
        # Refitting a primal LinearSVC at tol=1e-4 on a different platform can
        # stop at a different iteration. Do NOT claim identical fresh-fit
        # margins/AP/PR, or loosen the saved-pipeline replay tolerance to hide it.
        # Classification, confusion counts, selected settings and all other
        # methods' numerical results still have to agree.
        if relative in {"metrics.csv", "predictions.csv", PR_EXPORT}:
            a, b = left[left.model == "linear_svm"], right[right.model == "linear_svm"]
            if relative == "metrics.csv":
                numerical_variation["SVM_test_AP"] = {"original": float(a.average_precision.iloc[0]),
                                                      "rebuilt": float(b.average_precision.iloc[0])}
                svm_excluded = ["average_precision"]
            elif relative == "predictions.csv":
                numerical_variation["SVM_test_max_absolute_margin_difference"] = float(np.max(np.abs(a.score.to_numpy() - b.score.to_numpy())))
                svm_excluded = ["score"]
            else:
                numerical_variation["SVM_PR_point_counts"] = {"original": len(a), "rebuilt": len(b)}
                svm_excluded = list(left.columns)
            if relative != PR_EXPORT:
                assert_frame_equal(a.drop(columns=svm_excluded).reset_index(drop=True),
                                   b.drop(columns=svm_excluded).reset_index(drop=True),
                                   check_dtype=False, check_exact=False, rtol=1e-7, atol=1e-8, obj=relative + ":SVM")
            left = left[left.model != "linear_svm"].reset_index(drop=True)
            right = right[right.model != "linear_svm"].reset_index(drop=True)
            scope = "all_non_timing_fields; SVM numerical variation reported separately"
            if relative == PR_EXPORT:
                scope += "; each model version verified against its own fit"
        elif relative == "outputs/models/linear_svm_validation_predictions.csv":
            numerical_variation["SVM_validation_max_absolute_margin_difference"] = float(np.max(np.abs(left.margin.to_numpy() - right.margin.to_numpy())))
            left, right = left.drop(columns="margin"), right.drop(columns="margin")
            scope = "all_fields_except_refitted_SVM_margin"
        elif relative == "outputs/evaluation/default_top_test_errors.csv":
            left = left.drop(columns=["score", "distance_from_boundary"])
            right = right.drop(columns=["score", "distance_from_boundary"])
            scope = "same_ranked_error_rows_text_labels_and_metadata; refitted_SVM_margins_reported_separately"
        assert_frame_equal(left, right, check_dtype=False, check_exact=False, rtol=1e-7, atol=1e-8,
                           obj=relative)
        compared.append({"file": relative, "rows": len(pd.read_csv(rebuilt / relative)), "status": "PASS", "comparison_scope": scope})

    for key in ("default_model", "chosen_using", "test_was_not_used_for_selection", "fixed_model_order"):
        if old[key] != new[key]:
            raise AssertionError(f"Selection differs: {key}")
    entries = {item["model"]: item for item in new["models"]}
    for before in old["models"]:
        after = entries[before["model"]]
        if before["configuration"] != after["configuration"]:
            raise AssertionError(f"Selected configuration differs: {before['model']}")
        if before["pipeline_path"] is None:
            continue
        a = joblib.load(trusted_model_file(reference, before["pipeline_path"]))
        b = joblib.load(trusted_model_file(rebuilt, after["pipeline_path"]))
        if a.named_steps["tfidf"].vocabulary_ != b.named_steps["tfidf"].vocabulary_:
            raise AssertionError(f"Vocabulary differs: {before['model']}")
        np.testing.assert_allclose(a.named_steps["tfidf"].idf_, b.named_steps["tfidf"].idf_, atol=1e-12, rtol=0)
        if before["model"] == "linear_svm":
            numerical_variation["SVM_solver_iterations"] = {"original": int(a.named_steps["model"].n_iter_),
                                                          "rebuilt": int(b.named_steps["model"].n_iter_)}
            # Each submitted PR/AP result must be correct for ITS OWN fitted
            # model. No old score is copied into the reconstructed results.
            for directory, pipeline in ((reference, a), (rebuilt, b)):
                scores = pipeline.decision_function(list(restored["test"]["text"]))
                labels = np.asarray(restored["test"]["label"])
                measures = pd.read_csv(directory / "metrics.csv", float_precision="round_trip")
                actual_ap = float(measures.loc[measures.model == "linear_svm", "average_precision"].iloc[0])
                np.testing.assert_allclose(actual_ap, average_precision_score(labels, scores), atol=1e-12, rtol=0)
                precision, recall, thresholds = precision_recall_curve(labels, scores)
                curves = pd.read_csv(directory / PR_EXPORT, float_precision="round_trip")
                curve = curves[curves.model == "linear_svm"]
                np.testing.assert_allclose(curve.precision, precision, atol=1e-12, rtol=0)
                np.testing.assert_allclose(curve.recall, recall, atol=1e-12, rtol=0)
                np.testing.assert_allclose(curve.threshold.iloc[:-1], thresholds, atol=1e-12, rtol=0)
    return {"cleaned_rows_identical_including_text_and_metadata": counts,
            "compared_csvs": compared, "test_predictions_matched": 5 * counts["test"],
            "validation_selection_and_four_TFIDF_vocabularies_match": True,
            "float_tolerance": {"absolute": 1e-8, "relative": 1e-7},
            "excluded_from_numeric_equality": sorted(TIMING_COLUMNS),
            "fresh_fit_SVM_numerical_variation": numerical_variation,
            "fresh_fit_SVM_margins_AP_PR_identical_claimed": False,
            "each_SVM_PR_AP_verified_against_its_own_fitted_pipeline": True,
            "frozen_pipeline_replay_tolerance_unchanged": {"absolute": 1e-8, "relative": 1e-7},
            "binary_model_hash_equality_claimed": False}


def reproduce(output: Path) -> dict:
    output = output.resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError("Use a new directory OUTSIDE the submitted repository")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing directory: {output}")
    output.mkdir(parents=True)
    logs = output / "reproduction_logs"
    logs.mkdir()
    before = protected_snapshot(ROOT)
    inputs = {}
    for source in sorted(ROOT.glob("*.py")) + [ROOT / "requirements.lock.txt", ROOT / "report.pdf",
                                              ROOT / ".streamlit/config.toml", ROOT / REVIEW_INPUT]:
        relative = source.relative_to(ROOT)
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        inputs[relative.as_posix()] = digest(source)
    receipt = {"status": "FAIL", "started_utc": datetime.now(timezone.utc).isoformat(),
               "python": platform.python_version(), "platform": platform.platform(),
               "input_code_report_and_lock_sha256": inputs,
               "copied_scientific_artifacts": [], "manual_review_input": REVIEW_INPUT, "stages": [],
               "original_experiment_chronology": "See report.pdf and ai_log.md; this is a later independent reconstruction.",
               "rebuild_order": "All reconstructed validation experiments precede the one Test evaluation in this fresh workspace."}
    receipt_path = output / "reproduction_report.json"
    env = dict(os.environ, MPLBACKEND="Agg", HF_DATASETS_DISABLE_PROGRESS_BARS="1",
               PYTHONHASHSEED="42", PYTHONUTF8="1", PROMPTSHIELD_RAW_DIR=str(output / "data/raw_source"))
    try:
        for index, (name, arguments) in enumerate(STAGES, 1):
            command = [sys.executable, *arguments]
            log = logs / f"{index:02d}_{name}.log"
            print(f"[{index:02d}/{len(STAGES)}] RUN {' '.join(command)}", flush=True)
            started = perf_counter()
            with log.open("w", encoding="utf-8") as stream:
                completed = subprocess.run(command, cwd=output, env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, text=True, timeout=1200)
            stage = {"name": name, "command": ["python", *arguments], "exit_code": completed.returncode,
                     "seconds": round(perf_counter() - started, 3), "log": str(log.relative_to(output)),
                     "log_sha256": digest(log)}
            receipt["stages"].append(stage)
            if completed.returncode:
                raise RuntimeError(f"Stage failed: {name}; see {log}")
            print(f"             PASS ({stage['seconds']}s)", flush=True)
        receipt["comparison"] = compare_scientific_results(ROOT, output)
        receipt["source_download"] = json.loads((output / "data/raw_source/source_receipt.json").read_text("utf-8"))
        receipt["rebuilt_artifact_sha256"] = protected_snapshot(output)
        receipt["status"] = "PASS"
    except Exception as error:
        receipt["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        unchanged = before == protected_snapshot(ROOT)
        receipt["reference_scientific_artifacts_unchanged"] = unchanged
        if not unchanged:
            receipt["status"] = "FAIL"
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if not unchanged:
            raise AssertionError("Original scientific evidence changed during reproduction")
    print(f"PASS: upstream -> clean rows -> fitted models -> selected default -> Test and diagnostics.\nReceipt: {receipt_path}")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reproduce(args.output_dir)


if __name__ == "__main__":
    main()
