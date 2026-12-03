"""Safe parsing of frozen Windows paths on Linux/Windows.

Synthetic paths only; no model files are loaded.
"""
from pathlib import Path

import pytest

from portable_paths import trusted_model_file
from build_config import compatible_frozen_config


def test_legacy_windows_and_posix_names_resolve_to_same_file(tmp_path):
    model_dir = tmp_path / "artifacts" / "models"
    model_dir.mkdir(parents=True)
    model_file = model_dir / "linear_svm_pipeline.joblib"
    model_file.write_bytes(b"fake-test-only-bytes")
    legacy = r"artifacts\models\linear_svm_pipeline.joblib"
    portable = "artifacts/models/linear_svm_pipeline.joblib"
    assert trusted_model_file(tmp_path, legacy) == model_file.resolve()
    assert trusted_model_file(tmp_path, portable) == model_file.resolve()


@pytest.mark.parametrize("bad", [
    "../artifacts/models/evil.joblib",
    "artifacts/models/../../etc/passwd",
    "/artifacts/models/evil.joblib",
    r"C:\\artifacts\\models\\evil.joblib",
    r"\\\\server\\share\\evil.joblib",
    "artifacts/models/subdir/evil.joblib",
    "artifacts/models/../evil.joblib",
    "artifacts/models/other.pkl",
    "",
])
def test_invalid_or_outside_model_path_is_rejected(tmp_path, bad):
    (tmp_path / "artifacts" / "models").mkdir(parents=True)
    with pytest.raises(ValueError):
        trusted_model_file(tmp_path, bad)


def test_config_allows_only_matching_python_313_patch_version():
    baseline = {"environment": {"python": "3.13.17", "dependency_versions":
                                 {"scikit-learn": "1.9.1"}}, "selection": {"default_model": "linear_svm"}}
    check = {"environment": {"python": "3.13.5", "dependency_versions":
                              {"scikit-learn": "1.9.1"}}, "selection": {"default_model": "linear_svm"}}
    assert compatible_frozen_config(baseline, check)
    check["environment"]["dependency_versions"]["scikit-learn"] = "1.8.0"
    assert not compatible_frozen_config(baseline, check)
    check["environment"]["dependency_versions"]["scikit-learn"] = "1.9.1"
    check["environment"]["python"] = "3.12.9"
    assert not compatible_frozen_config(baseline, check)
