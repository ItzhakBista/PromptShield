"""Regression: the actual threshold-sweep CLI must run in isolation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parent


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_actual_threshold_sweep_cli_writes_only_temporary_outputs():
    protected = [
        ROOT / "selection_manifest.json",
        ROOT / "artifacts/models/logistic_pipeline.joblib",
        ROOT / "outputs/experiments/logistic_threshold_sweep.csv",
    ]
    before = [_sha(path) for path in protected]
    with TemporaryDirectory(prefix="promptshield_sweep_replay_") as tmp:
        out = Path(tmp) / "separate_outputs"
        # cwd deliberately is NOT the project folder: tests ROOT anchoring too.
        process = subprocess.run(
            [sys.executable, str(ROOT / "logistic_threshold_sweep.py"),
             "--output-dir", str(out)],
            cwd=tmp,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        assert process.returncode == 0, (process.stdout + "\n" + process.stderr)[-5000:]
        csv = pd.read_csv(out / "logistic_threshold_sweep.csv")
        assert len(csv) == 22
        assert (csv["rule"] == "numeric_threshold").sum() == 21
        assert (csv["rule"] == "flag_none").sum() == 1
        at_half = csv[(csv["rule"] == "numeric_threshold") & (csv["threshold"] == 0.50)]
        assert len(at_half) == 1
        assert abs(float(at_half.iloc[0]["f1"]) - 0.9562790697674418) < 1e-6
        assert (out / "logistic_threshold_rates.png").is_file()
        assert (out / "logistic_threshold_counts.png").is_file()
        metadata = json.loads((out / "logistic_threshold_sweep_metadata.json").read_text("utf-8"))
        assert metadata["test_accessed"] is False
        assert metadata["altered_default_or_selected_models"] is False
    assert before == [_sha(path) for path in protected], "Protected evidence changed during replay"
