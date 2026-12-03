"""PromptShield — 'Analyze a Prompt' Streamlit page.

Uses only frozen, locally saved models; never fits or changes a pipeline.
Test labels are accessed only when 'Reveal recorded label' is clicked.
Manually entered text remains in Streamlit session state, never written to disk.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from portable_paths import trusted_model_file

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from datasets import load_from_disk

MODEL_ORDER = (
    "majority_baseline",
    "multinomial_naive_bayes",
    "l1_logistic_regression",
    "linear_svm",
    "random_forest",
)
MODEL_TITLES = {
    "majority_baseline": "Majority Baseline",
    "multinomial_naive_bayes": "Multinomial Naive Bayes",
    "l1_logistic_regression": "L1 Logistic Regression",
    "linear_svm": "Linear SVM",
    "random_forest": "Random Forest",
}
SCORE_TOLERANCE_ABS = 1e-8
SCORE_TOLERANCE_REL = 1e-7


def sha256_file(path: Path) -> str:
    """Hash the exact saved artifact: models must match frozen selection."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def get_frozen_registry(root: Path) -> tuple[dict, dict[str, dict]]:
    """Validate manifest metadata; never derive model paths from UI input."""
    manifest_path = root / "selection_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing frozen selection: {manifest_path}")
    manifest = read_json(manifest_path)
    if manifest.get("chosen_using") != "validation_only":
        raise ValueError("Selection manifest must be validation-only")
    if manifest.get("test_was_not_used_for_selection") is not True:
        raise ValueError("Selection manifest has no validation-only certification")
    if manifest.get("fixed_model_order") != list(MODEL_ORDER):
        raise ValueError("Selection manifest has an unexpected model order")
    if manifest.get("default_model") not in MODEL_ORDER:
        raise ValueError("Selection manifest contains an unknown default")

    models = manifest.get("models", [])
    if not isinstance(models, list) or len(models) != len(MODEL_ORDER):
        raise ValueError("Selection manifest must define exactly five methods")
    entries = {row["model"]: row for row in models}
    if set(entries) != set(MODEL_ORDER):
        raise ValueError("Frozen model set does not match the required five methods")
    return manifest, entries


def trusted_pipeline_path(root: Path, entry: dict, model_name: str) -> tuple[Path, str]:
    """Accept only a known model artifact in our project directory."""
    if model_name not in MODEL_ORDER or model_name == "majority_baseline":
        raise ValueError("This model has no learned pipeline")
    raw_path = entry.get("pipeline_path")
    expected_hash = entry.get("pipeline_sha256")
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"Missing pipeline path for {model_name}")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ValueError(f"Missing frozen SHA-256 for {model_name}")
    path = trusted_model_file(root, raw_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved pipeline is missing: {path}")
    if sha256_file(path) != expected_hash:
        raise ValueError(f"Frozen pipeline hash mismatch for {model_name}")
    return path, expected_hash


@st.cache_resource(show_spinner="Loading frozen model...")
def load_frozen_pipeline(path_str: str, verified_sha256: str):
    """Cache a local, previously verified model. Never load untrusted Joblib."""
    # The hash argument is a cache key: a new model version cannot reuse an old cache.
    return joblib.load(path_str)


@st.cache_data(show_spinner="Loading Test message references...")
def load_test_catalog(dataset_path: str) -> list[dict[str, str]]:
    """Read only neutral IDs and text for the selector (no labels/metadata)."""
    test = load_from_disk(dataset_path)["test"]
    catalog = []
    for row in test:
        row_id = row["row_id"]
        message = row["text"]
        if not isinstance(row_id, str) or not row_id.startswith("test:"):
            raise ValueError("Every Test message needs a stable neutral test: ID")
        if not isinstance(message, str):
            raise ValueError(f"Non-string Test message: {row_id}")
        catalog.append({"row_id": row_id, "text": message})
    if not catalog or len({r["row_id"] for r in catalog}) != len(catalog):
        raise ValueError("Test catalog is empty or has duplicate row IDs")
    return catalog


@st.cache_data(show_spinner=False)
def load_replay_predictions(csv_path: str) -> pd.DataFrame:
    """Intentionally read no actual_label; the label is hidden until reveal."""
    frame = pd.read_csv(
        csv_path,
        usecols=["row_id", "model", "predicted_label", "score"],
        dtype={"row_id": str, "model": str},
    )
    if frame.duplicated(["row_id", "model"]).any():
        raise ValueError("Duplicate saved predictions for a Test row and model")
    return frame


def check_saved_replay(root: Path, model_name: str, row_id: str,
                       predicted_label: int, score: float | None) -> None:
    """Independent check against the frozen final Test prediction CSV."""
    predictions_path = root / "predictions.csv"
    if not predictions_path.is_file():
        raise FileNotFoundError("Missing predictions.csv; run frozen Test evaluation first")
    frame = load_replay_predictions(str(predictions_path))
    matched = frame.loc[(frame["model"] == model_name) & (frame["row_id"] == row_id)]
    if len(matched) != 1:
        raise ValueError(f"No unique frozen Test replay for {row_id} / {model_name}")
    saved = matched.iloc[0]
    if int(saved["predicted_label"]) != predicted_label:
        raise AssertionError("Displayed class differs from saved Test prediction")
    if score is None:
        if not pd.isna(saved["score"]):
            raise AssertionError("Baseline unexpectedly has a saved numerical score")
    else:
        if pd.isna(saved["score"]) or not np.isclose(
            score, float(saved["score"]),
            atol=SCORE_TOLERANCE_ABS,
            rtol=SCORE_TOLERANCE_REL,
        ):
            raise AssertionError("Displayed score differs from saved unrounded Test score")


def get_recorded_test_label(dataset_path: Path, row_id: str) -> int:
    """Only call following a separate, explicit Reveal click."""
    test = load_from_disk(str(dataset_path))["test"]
    for row in test:
        if row["row_id"] == row_id:
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"Invalid recorded label for {row_id}")
            return label
    raise KeyError(f"Test row not found: {row_id}")


def clear_analysis() -> None:
    """Reset prediction and reveal when source, text, row, or model changes."""
    st.session_state.pop("ps_analysis_result", None)
    st.session_state["ps_reveal_recorded_label"] = False


def input_fingerprint(source: str, model: str, row_id: str | None, text: str) -> str:
    payload = json.dumps(
        [source, model, row_id, text],
        ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def analyze_text(root: Path, model_name: str, message: str, entry: dict) -> dict:
    """Perform inference on *text only*; never pass label or metadata to model."""
    if not message.strip():
        raise ValueError("Enter a nonempty message (whitespace alone is not valid)")

    if model_name == "majority_baseline":
        majority = int(read_json(root / "outputs" / "models" /
                                 "baseline_validation.json")["majority_class"])
        if majority not in (0, 1):
            raise ValueError("Invalid saved majority class")
        return {
            "predicted_label": majority,
            "score": None,
            "score_type": "hard_label_only",
            "threshold": None,
            "decision_rule": f"Always predict training majority class {majority}",
            "feature_count": None,
            "top_features": [],
            "version": "baseline_validation.json",
        }

    path, digest = trusted_pipeline_path(root, entry, model_name)
    pipeline = load_frozen_pipeline(str(path), digest)
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Saved model class order must be [0, 1]")
    if "tfidf" not in pipeline.named_steps:
        raise ValueError("Saved pipeline has no TF-IDF component")

    vectorizer = pipeline.named_steps["tfidf"]
    row = vectorizer.transform([message])
    feature_names = vectorizer.get_feature_names_out()
    top_features = sorted(
        [(str(feature_names[i]), float(weight))
         for i, weight in zip(row.indices, row.data)],
        key=lambda r: (-r[1], r[0]),
    )[:10]
    # For both calls below, pass original text through the entire saved Pipeline.
    if model_name == "linear_svm":
        score = float(np.asarray(pipeline.decision_function([message]))[0])
        pred = int(score >= 0.0)
        score_type = "signed_margin"
        threshold = 0.0
        rule = "Flag Attack (1) if signed margin >= 0.00"
    else:
        score = float(np.asarray(pipeline.predict_proba([message]))[0, 1])
        if not np.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("Model returned an invalid probability estimate")
        pred = int(score >= 0.50)
        score_type = "uncalibrated_model_probability"
        threshold = 0.50
        rule = "Flag Attack (1) if class-1 estimate >= 0.50"

    if not np.isfinite(score):
        raise ValueError("Model returned a non-finite score")
    return {
        "predicted_label": pred,
        "score": score,
        "score_type": score_type,
        "threshold": threshold,
        "decision_rule": rule,
        "feature_count": int(row.nnz),
        "top_features": top_features,
        "version": digest[:12],
    }


def display_analysis(result: dict, source: str, message: str) -> None:
    """Display the prediction, not the ground truth."""
    st.subheader("Prediction from frozen model")
    a, b, c = st.columns(3)
    a.metric("Predicted class", "Attack (1)" if result["predicted_label"] else "Benign (0)")
    b.metric("Input length", f"{len(message):,} characters")
    c.metric("Recognised features", (
        "Not applicable" if result["feature_count"] is None
        else str(result["feature_count"])
    ))
    st.write("**Exact class rule:**", result["decision_rule"])
    if result["score"] is None:
        st.info("Majority Baseline does not inspect the text and has no probability or ranking score.")
    elif result["score_type"] == "signed_margin":
        st.write(f"**SVM signed margin:** `{result['score']:.10f}` (decision boundary: 0.00)")
        st.caption("Margin is a signed score in model units, NOT a probability.")
    else:
        st.write(f"**Class-1 model estimate:** `{result['score']:.10f}` (threshold: 0.50)")
        st.caption("This is an uncalibrated probability estimate, not a verified attack likelihood.")

    st.caption(f"Saved model version: {result['version']}")
    if result["feature_count"] is None:
        st.caption("The baseline has no text features to inspect.")
    elif result["feature_count"] == 0:
        st.warning(
            "No terms in this message are recognised by the saved TF-IDF vocabulary. "
            "A prediction is still returned, but it has no recognised lexical evidence."
        )
    else:
        st.write("**Top recognised features (TF-IDF weights):**")
        st.dataframe(
            pd.DataFrame(result["top_features"], columns=["feature", "tfidf_weight"]),
            hide_index=True, width="stretch",
        )
    if source == "New text":
        st.info("This new message has no verified label. Correctness cannot be determined here.")


def display_recorded_outcome(pred: int, label: int) -> None:
    outcome = {
        (1, 1): "True positive — flagged and recorded as Attack (1)",
        (1, 0): "False positive — flagged but recorded as Benign (0)",
        (0, 1): "False negative — missed a recorded Attack (1)",
        (0, 0): "True negative — not flagged and recorded as Benign (0)",
    }[(pred, label)]
    st.metric("Recorded Test label", "Attack (1)" if label == 1 else "Benign (0)")
    st.write("**Comparison:**", outcome)
    st.caption("This is the benchmark's recorded label; it is not proof of real-world attack success.")


def render_analyze_prompt(root: Path, dataset_path: Path) -> None:
    st.header("Analyze a Prompt")
    st.write(
        "Enter your own message or replay a held-out Test message. "
        "Only the original text reaches the saved classifier. "
        "For Test examples, the recorded label stays hidden until a separate reveal action."
    )

    try:
        manifest, registry = get_frozen_registry(root)
        if not dataset_path.is_dir():
            raise FileNotFoundError(f"Missing cleaned dataset: {dataset_path}")
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as err:
        st.error(f"Missing or invalid frozen artifacts: {err}")
        return

    default_model = manifest["default_model"]
    options = [default_model] + [m for m in MODEL_ORDER if m != default_model]
    st.caption(
        f"Frozen default: {MODEL_TITLES[default_model]} · "
        f"Selection manifest version {manifest.get('version', '(unknown)')} · "
        "chosen on Validation, not Test"
    )

    source = st.radio(
        "Input source", ["New text", "Held-out Test example"],
        horizontal=True, key="ps_source", on_change=clear_analysis,
    )
    model_name = st.selectbox(
        "Saved model", options=options,
        format_func=lambda name: MODEL_TITLES[name],
        key="ps_selected_model", on_change=clear_analysis,
    )

    row_id = None
    if source == "New text":
        message = st.text_area(
            "Message to analyse", height=160,
            placeholder="Type or paste a message...",
            key="ps_new_message", on_change=clear_analysis,
        )
    else:
        try:
            catalog = load_test_catalog(str(dataset_path))
        except (KeyError, FileNotFoundError, ValueError) as err:
            st.error(f"Could not prepare Test message selector: {err}")
            return
        reference_to_text = {row["row_id"]: row["text"] for row in catalog}
        row_id = st.selectbox(
            "Neutral Test reference (no label shown)",
            options=list(reference_to_text),
            key="ps_selected_test_row", on_change=clear_analysis,
        )
        message = reference_to_text[row_id]
        st.caption("Original held-out text (not interpreted as instructions):")
        st.code(message, language=None)

    fingerprint = input_fingerprint(source, model_name, row_id, message)
    saved_result = st.session_state.get("ps_analysis_result")
    if saved_result is not None and saved_result.get("fingerprint") != fingerprint:
        clear_analysis()
        saved_result = None

    if st.button("Analyze", type="primary", key="ps_analyze_button"):
        clear_analysis()
        saved_result = None  # Never show a stale answer if inference/replay fails.
        if not message.strip():
            st.warning("Please enter nonempty text before analysing a prompt.")
        else:
            try:
                result = analyze_text(root, model_name, message, registry[model_name])
                if row_id is not None:
                    check_saved_replay(
                        root, model_name, row_id,
                        result["predicted_label"], result["score"],
                    )
                result["fingerprint"] = fingerprint
                result["source"] = source
                result["row_id"] = row_id
                result["model"] = model_name
                st.session_state["ps_analysis_result"] = result
                saved_result = result
            except (OSError, RuntimeError, ValueError, KeyError, AssertionError, IndexError) as err:
                st.error(f"Prediction/replay verification failed: {err}")

    if saved_result is None:
        st.caption("No prediction shown yet. Select a message and press Analyze.")
        return

    st.divider()
    display_analysis(saved_result, source, message)
    if row_id is not None:
        st.success(
            "Replayed prediction matches predictions.csv, including the saved score "
            f"(absolute tolerance {SCORE_TOLERANCE_ABS}, relative tolerance {SCORE_TOLERANCE_REL})."
        )
        if st.button("Reveal recorded label", key="ps_reveal_button"):
            st.session_state["ps_reveal_recorded_label"] = True
        if st.session_state.get("ps_reveal_recorded_label", False):
            try:
                recorded_label = get_recorded_test_label(dataset_path, row_id)
                display_recorded_outcome(saved_result["predicted_label"], recorded_label)
            except (KeyError, ValueError, OSError) as err:
                st.error(f"Recorded label could not be revealed: {err}")
