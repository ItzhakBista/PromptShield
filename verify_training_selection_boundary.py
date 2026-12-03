"""Deep, isolated Test-independence replay of PromptShield's REAL development code.

Unlike the fast, frozen-artifact checks, this script RUNS the five original
training scripts and the actual default-selection script TWICE in temporary
workspaces. Train and Validation are exactly identical; only the already-frozen
Test text and labels are changed in the second workspace.

This is intentionally a separate command, not part of the fast pytest suite:
    python verify_training_selection_boundary.py

The original cleaned dataset, saved models, validation results and Test benchmark
are never edited or replaced. On success, only a new JSON verification report
is written under outputs/verification/ in the original project.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parent

# Actual, existing development scripts; no simplified reimplementation of fitting.
DEVELOPMENT_SCRIPTS = (
    "baseline.py",
    "naive_bayes.py",
    "logistic_regression.py",
    "linear_svm.py",
    "random_forest.py",
    "select_default_model.py",
)
CANDIDATE_TABLES = (
    "naive_bayes_validation.csv",
    "logistic_validation.csv",
    "linear_svm_validation.csv",
    "random_forest_validation.csv",
)
FROZEN_ARTIFACTS = (
    "config.json",
    "selection_manifest.json",
    "validation_results.csv",
    "metrics.csv",
    "predictions.csv",
    "artifacts/models/naive_bayes_pipeline.joblib",
    "artifacts/models/logistic_pipeline.joblib",
    "artifacts/models/linear_svm_pipeline.joblib",
    "artifacts/models/random_forest_pipeline.joblib",
)
TEST_MARKER = "zzzzheldoutindependenceprobezzzz"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perturb_frozen_test(record: dict, index: int) -> dict:
    """Change only held-out Test content/labels; leave other schema fields intact."""
    return {
        "text": f"{TEST_MARKER} probeindex{index:06d} " + str(record["text"]),
        "label": 1 - int(record["label"]),
    }


def prepare_datasets(original_data_dir: Path, baseline: Path, changed: Path):
    """Materialize two isolated copies; do not rerun split cleaning or audit."""
    from datasets import DatasetDict, load_from_disk  # Available in locked env.

    ds = load_from_disk(str(original_data_dir))
    if sorted(ds.keys()) != ["test", "train", "validation"]:
        raise AssertionError("Expected exactly the original Train/Validation/Test splits")
    for part in ("train", "validation"):
        if len(ds[part]) == 0:
            raise AssertionError(f"Missing original {part} data")

    modified_test = ds["test"].map(
        perturb_frozen_test,
        with_indices=True,
        load_from_cache_file=False,
        # Avoid writing a mutated held-out Test cache next to the source split.
        # The 942-row probe fits in memory; only temp workspaces are saved.
        keep_in_memory=True,
        desc="Change held-out Test only in temporary copy",
    )
    if len(modified_test) != len(ds["test"]):
        raise AssertionError("Test split size changed")
    assert modified_test[0]["text"] != ds["test"][0]["text"]
    assert modified_test[0]["label"] != ds["test"][0]["label"]

    second = DatasetDict({
        "train": ds["train"],
        "validation": ds["validation"],
        "test": modified_test,
    })
    (baseline / "data").mkdir(parents=True, exist_ok=True)
    (changed / "data").mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(baseline / "data/cleaned_dataset"))
    second.save_to_disk(str(changed / "data/cleaned_dataset"))

    # Verify the ACTUAL serialized train/validation copies are byte-for-byte
    # equivalent as records, rather than assuming a shared Python reference.
    from_disk_a = load_from_disk(str(baseline / "data/cleaned_dataset"))
    from_disk_b = load_from_disk(str(changed / "data/cleaned_dataset"))
    for part in ("train", "validation"):
        if from_disk_a[part].to_dict() != from_disk_b[part].to_dict():
            raise AssertionError(f"{part} differs between temporary replay copies")
    if from_disk_a["test"].to_dict() == from_disk_b["test"].to_dict():
        raise AssertionError("Held-out Test was not mutated as intended")

    return list(ds["validation"]["text"]), {
        "train": len(ds["train"]),
        "validation": len(ds["validation"]),
        "test": len(ds["test"]),
        "mutated_test_rows": len(modified_test),
    }


def execute_development_scripts(workspace: Path):
    """Execute the original CLI scripts, with all relative writes inside temp."""
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = "42"
    for script in DEVELOPMENT_SCRIPTS:
        result = subprocess.run(
            [sys.executable, str(ROOT / script)],
            cwd=str(workspace),
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
            check=False,
        )
        if result.returncode:
            tail = "\n".join(result.stdout.splitlines()[-45:])
            raise RuntimeError(
                f"Development script {script} failed in isolated copy "
                f"(exit={result.returncode}):\n{tail}"
            )
        print(f"[PASS] {workspace.name}: {script}", flush=True)


def compare_fitted_estimators(left, right, name: str):
    """Compare learned parameters, not just predictions or model file hashes."""
    if type(left) is not type(right):
        raise AssertionError(f"{name}: different estimator classes")
    if left.get_params(deep=False) != right.get_params(deep=False):
        raise AssertionError(f"{name}: different estimator settings")

    for attr in (
        "classes_", "coef_", "intercept_", "n_iter_", "class_count_",
        "feature_count_", "feature_log_prob_", "class_log_prior_",
        "feature_importances_",
    ):
        exists_left, exists_right = hasattr(left, attr), hasattr(right, attr)
        if exists_left != exists_right:
            raise AssertionError(f"{name}: fitted attribute {attr} missing")
        if exists_left:
            np.testing.assert_array_equal(
                np.asarray(getattr(left, attr)), np.asarray(getattr(right, attr)),
                err_msg=f"{name}: fitted {attr} changed when only Test changed",
            )

    if hasattr(left, "estimators_"):
        if len(left.estimators_) != len(right.estimators_):
            raise AssertionError(f"{name}: number of forest trees changed")
        for index, (tree_a, tree_b) in enumerate(zip(left.estimators_, right.estimators_)):
            if tree_a.get_params(deep=False) != tree_b.get_params(deep=False):
                raise AssertionError(f"{name}: tree {index} hyperparameters changed")
            state_a, state_b = tree_a.tree_.__getstate__(), tree_b.tree_.__getstate__()
            if state_a.keys() != state_b.keys():
                raise AssertionError(f"{name}: tree {index} state fields changed")
            for key in state_a:
                np.testing.assert_array_equal(
                    np.asarray(state_a[key]), np.asarray(state_b[key]),
                    err_msg=f"{name}: fitted tree {index}, {key} changed",
                )


def compare_fitted_pipelines(first, second, name: str, validation_texts):
    """Assert identical Train-fitted vocabulary, IDF and learned model state."""
    vec_a, vec_b = first.named_steps["tfidf"], second.named_steps["tfidf"]
    if vec_a.get_params() != vec_b.get_params():
        raise AssertionError(f"{name}: vectorizer settings differ")
    if vec_a.vocabulary_ != vec_b.vocabulary_:
        raise AssertionError(f"{name}: learned TF-IDF vocabulary differs")
    np.testing.assert_array_equal(
        vec_a.idf_, vec_b.idf_, err_msg=f"{name}: learned TF-IDF IDF changed"
    )
    if TEST_MARKER in vec_a.vocabulary_ or TEST_MARKER in vec_b.vocabulary_:
        raise AssertionError(f"{name}: unique Test term leaked into TF-IDF")

    compare_fitted_estimators(
        first.named_steps["model"], second.named_steps["model"], name
    )
    # Functional cross-check on ALL original Validation messages.
    np.testing.assert_array_equal(
        first.predict(validation_texts), second.predict(validation_texts),
        err_msg=f"{name}: Validation predictions changed",
    )
    score_method = "decision_function" if name == "linear_svm" else "predict_proba"
    np.testing.assert_array_equal(
        getattr(first, score_method)(validation_texts),
        getattr(second, score_method)(validation_texts),
        err_msg=f"{name}: Validation scores changed",
    )


def compare_selection_and_training(baseline: Path, changed: Path, validation_texts):
    first = json.loads((baseline / "selection_manifest.json").read_text("utf-8"))
    second = json.loads((changed / "selection_manifest.json").read_text("utf-8"))
    fixed = json.loads((ROOT / "selection_manifest.json").read_text("utf-8"))
    if first["default_model"] != second["default_model"]:
        raise AssertionError("Test mutation altered the selected default model")
    if first["default_model"] != fixed["default_model"]:
        raise AssertionError("Fresh training picked a different default than the frozen benchmark")
    if first["default_configuration"] != second["default_configuration"]:
        raise AssertionError("Test mutation altered default hyperparameters")
    if not (first["chosen_using"] == second["chosen_using"] == "validation_only"):
        raise AssertionError("Selection was not Validation-only")

    # Comparison uses the output of the REAL select_default_model.py script.
    assert_frame_equal(
        pd.read_csv(baseline / "validation_results.csv"),
        pd.read_csv(changed / "validation_results.csv"),
        check_exact=True,
    )
    for table in CANDIDATE_TABLES:
        a = pd.read_csv(baseline / "outputs/models" / table)
        b = pd.read_csv(changed / "outputs/models" / table)
        # Timing is not a selection input and naturally changes between runs.
        a = a.drop(columns=["fit_seconds"], errors="ignore")
        b = b.drop(columns=["fit_seconds"], errors="ignore")
        assert_frame_equal(a, b, check_exact=True)

    verified = []
    for entry_a, entry_b in zip(first["models"], second["models"], strict=True):
        name = entry_a["model"]
        if name != entry_b["model"] or entry_a["configuration"] != entry_b["configuration"]:
            raise AssertionError(f"{name}: model selection changed")
        if name == "majority_baseline":
            assert entry_a["pipeline_path"] is None and entry_b["pipeline_path"] is None
            continue
        # Paths point only to the temporary workspaces' own fitted outputs.
        a_path = (baseline / entry_a["pipeline_path"]).resolve()
        b_path = (changed / entry_b["pipeline_path"]).resolve()
        for work, path in ((baseline, a_path), (changed, b_path)):
            model_dir = (work / "artifacts/models").resolve()
            if not path.is_relative_to(model_dir) or not path.is_file():
                raise AssertionError("Refused model path outside temporary artifact directory")
        if sha256(a_path) != entry_a["pipeline_sha256"]:
            raise AssertionError(f"{name}: baseline manifest SHA mismatch")
        if sha256(b_path) != entry_b["pipeline_sha256"]:
            raise AssertionError(f"{name}: changed manifest SHA mismatch")
        compare_fitted_pipelines(
            joblib.load(a_path), joblib.load(b_path), name, validation_texts
        )
        verified.append(name)
        print(f"[PASS] Test-independent fitted state: {name}", flush=True)
    if len(verified) != 4:
        raise AssertionError("Expected all four learned models to be compared")
    return first["default_model"], verified


def main(report_path: Path | None = None):
    print("=== FULL TRAIN / VALIDATION / TEST INDEPENDENCE REPLAY ===", flush=True)
    before = {rel: sha256(ROOT / rel) for rel in FROZEN_ARTIFACTS}
    with TemporaryDirectory(prefix="promptshield_test_boundary_") as scratch:
        scratch_path = Path(scratch)
        baseline = scratch_path / "original_test"
        changed = scratch_path / "mutated_test"
        baseline.mkdir()
        changed.mkdir()
        validation_texts, counts = prepare_datasets(
            ROOT / "data/cleaned_dataset", baseline, changed
        )
        print(f"[PASS] Isolated fixed Train/Validation; modified {counts['test']} Test rows")
        execute_development_scripts(baseline)
        execute_development_scripts(changed)
        chosen, verified = compare_selection_and_training(
            baseline, changed, validation_texts
        )

    after = {rel: sha256(ROOT / rel) for rel in FROZEN_ARTIFACTS}
    if before != after:
        raise AssertionError("Protected original benchmarks/models were modified")
    print("[PASS] Frozen original artifact SHA-256 unchanged", flush=True)

    result = {
        "status": "PASS",
        "scope": "full original training scripts and selection script executed twice",
        "splits": counts,
        "only_test_changed": True,
        "train_validation_identical": True,
        "vocabulary_idf_and_fitted_estimators_identical": True,
        "candidate_tables_and_selection_identical": True,
        "default_model": chosen,
        "learned_models_checked": verified,
        "frozen_source_artifacts_unchanged": True,
    }
    if report_path is not None:
        if not report_path.is_absolute():
            report_path = ROOT / report_path
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved verification report: {report_path}")
    print("=== FULL TRAINING TEST-BOUNDARY CHECK: PASS ===", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path,
        default=Path("outputs/verification/training_boundary_report.json"),
        help="A NEW JSON verification report; original model/benchmark files are unchanged",
    )
    main(report_path=parser.parse_args().report)
