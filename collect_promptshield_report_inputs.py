"""Collect non-model PromptShield report evidence into one shareable ZIP.

Run from the PromptShield project root with the project's Python.
Does not modify frozen pipelines, raw datasets, or test benchmark outputs.
"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "PromptShield_report_inputs.zip"

REQUIRED = [
    "config.json",
    "validation_results.csv",
    "metrics.csv",
    "predictions.csv",
    "data_audit.csv",
    "selection_manifest.json",
    "outputs/evaluation/default_top_test_errors.csv",
    "outputs/evaluation/default_error_groups.csv",
    "outputs/evaluation/logistic_reliability_10bins.csv",
    "outputs/experiments/logistic_threshold_sweep.csv",
    "outputs/experiments/logistic_l1_sparsity.csv",
    "outputs/experiments/logistic_ngram_comparison.csv",
]

OPTIONAL = [
    "README.md",
    "ai_log.md",
    "requirements.lock.txt",
    "outputs/verification/integration_report.json",
    "outputs/audit/split_manifest.csv",
    "outputs/eda/class_distribution.csv",
    "outputs/eda/length_bins.csv",
    "outputs/eda/length_statistics.csv",
    "outputs/eda/category_distribution.csv",
    "outputs/eda/category_comparison_proportions.csv",
    "outputs/eda/category_vs_label.csv",
    "outputs/eda/eda_metadata.json",
    "outputs/models/logistic_coefficients.csv",
]

# Charts are evidence, not raw data. Only include common image formats.
CHART_DIRS = [
    "outputs/eda",
    "outputs/experiments",
    "outputs/evaluation",
]


def main():
    missing = [p for p in REQUIRED if not (ROOT / p).is_file()]
    if missing:
        print("Missing required report evidence:")
        for p in missing:
            print("  -", p)
        print("No ZIP was created. Check filenames or paths.")
        sys.exit(1)

    selected = {Path(p) for p in REQUIRED + OPTIONAL if (ROOT / p).is_file()}

    for subdir in CHART_DIRS:
        folder = ROOT / subdir
        if folder.is_dir():
            for p in folder.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}:
                    selected.add(p.relative_to(ROOT))

    # Add small supplementary experiment tables, including independent-C bigram grid.
    experiment_dir = ROOT / "outputs/experiments"
    if experiment_dir.is_dir():
        for p in experiment_dir.glob("*.csv"):
            selected.add(p.relative_to(ROOT))
        for p in experiment_dir.glob("*.json"):
            selected.add(p.relative_to(ROOT))

    with ZipFile(OUT, "w", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        for relative in sorted(selected):
            archive.write(ROOT / relative, arcname=relative.as_posix())

    print("[PASS] Report evidence bundle created:", OUT)
    print("Files:", len(selected))
    print("Size: %.2f MB" % (OUT.stat().st_size / (1024 * 1024)))
    print("No model files or raw datasets were included.")
    print("Existing results and model files were not modified.")


if __name__ == "__main__":
    main()
