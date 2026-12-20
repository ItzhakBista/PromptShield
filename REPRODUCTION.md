# Reproduce PromptShield from the pinned source

This is a tested reconstruction workflow, separate from the read-only frozen
dashboard. It downloads upstream data, recreates the audited partitions, fits
the candidates, selects on Validation, runs the diagnostic experiments and
evaluates Test once in the newly created workspace. It then checks the results
against the submitted scientific evidence. Original artifacts are not replaced.

## Start in a fresh clone and environment

Windows PowerShell:

```powershell
git clone https://github.com/ItzhakBista/PromptShield.git
cd PromptShield
git rev-parse HEAD
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe reproduce_project.py --output-dir ..\PromptShield-rebuilt
```

Linux/macOS:

```bash
git clone https://github.com/ItzhakBista/PromptShield.git
cd PromptShield
git rev-parse HEAD
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip check
.venv/bin/python reproduce_project.py --output-dir ../PromptShield-rebuilt
```

For assessment of a particular submission, run `git checkout --detach FULL_SHA`
after cloning, using the full SHA supplied in the course submission. The output
directory must not already exist and must be outside the source repository.
No paid API, login or new third-party account agreement is required by this
download path. Internet access to PyPI and the pinned Hugging Face source URLs
is required. Use normal TLS verification; a managed network may supply its CA
through `SSL_CERT_FILE`. No proxy, TLS or access restriction is disabled.

## Exact commands, inputs and outputs

The runner executes this sequence with the same Python interpreter, using the
new directory as the working directory. Run these commands individually there
only if diagnosing a failed stage; every stage's actual command and exit code
are recorded by the runner.

| Step | Command (`python …`) | Inputs | Outputs |
| --- | --- | --- | --- |
| 1 | `source_dataset.py` | Three immutable `core/*.parquet` URLs at revision `d7aaffe490e8704feba3c0444f5826a9ed1d3552` | `data/raw_source/`, three verified SHA-256 checksums and `source_receipt.json` |
| 2 | `data_audit.py` | Verified raw rows | `data_audit_initial.csv`, duplicate groups/rows and 70 near-duplicate candidate pairs in `outputs/audit/` |
| 3 | `review_near_duplicates.py` | Candidate pairs | Stable pair IDs, review template and readable review report |
| 4 | `finalize_data_audit.py` | Raw rows, exact reviewed pair fingerprint, curated `near_duplicate_assessments.csv` and the conservative linking policy | `data/cleaned_dataset/`, `data_audit.csv`, split manifest and reviewed decisions with per-pair evidence |
| 5 | `eda.py` | Clean Train/Validation | Class/category/length tables, plots, Train-derived bins and TV distance |
| 6 | `inspect_tfidf.py` | Clean Train/Validation | Train-only vocabulary diagnostics and `validation_empty_vectors.csv` |
| 7–11 | `baseline.py`, `naive_bayes.py`, `logistic_regression.py`, `linear_svm.py`, `random_forest.py` (one command each) | Clean Train/Validation and fixed candidate grids | Four fitted pipelines, baseline metadata, candidate tables and coefficients |
| 12 | `select_default_model.py` | Validation tables and fitted pipelines | `selection_manifest.json`, `validation_results.csv`; frozen SVM default |
| 13 | `logistic_threshold_sweep.py` | Frozen Logistic pipeline and Validation | 21 numeric thresholds plus `flag none`, CSVs, plots and metadata |
| 14 | `logistic_feature_experiments.py` | Train/Validation, saved L1 coefficients and frozen Logistic pipeline | L1 sparsity, fixed-C unigram/bigram experiment and supplementary pipeline |
| 15 | `repair_ngram_grid.py` | Train/Validation and same five-C candidate grid | Independently selected bigram C, named phrase features, comparison and supplementary pipeline |
| 16 | `evaluate_frozen_models.py` | Frozen reconstructed selection and common Test | `metrics.csv`, 4,710 predictions, PR/AP with split, label meanings and pipeline versions, Brier/reliability and error diagnostics |
| 17 | `build_config.py` | Newly reconstructed artifacts and current environment | Rebuilt `config.json`, including the newly serialized model hashes |
| 18 | `verify_project_integrity.py --no-report` | Reconstructed data/models/results | Seven independent integrity checks |
| 19 | `-m pytest -q` | Reconstructed project and original written report/theme configuration | Regression suite, including real Analyze/Reveal/reset interactions |
| 20 | `smoke_dashboard.py` | Reconstructed app and outputs | All four pages load successfully |
| Final | Runner comparison | Original evidence versus reconstructed evidence | `reproduction_report.json` with PASS/FAIL and field-level comparison scope |

Step 3 restores the stable review order; it does not ask a new automated model
to make new data decisions. Step 4 applies the previously reviewed policy only
when the exact 70-pair fingerprint matches. A changed source fails explicitly.

## Read the execution evidence

The output folder contains `reproduction_report.json` and one complete stage
log under `reproduction_logs/` per executed command. A failure retains its logs
and a FAIL receipt. Do not rerun into that folder; use a new output path.

The receipt records source URLs/checksums, input code/lock hashes, stage commands,
exit codes, elapsed times, log hashes and reconstructed artifact hashes. The
scientific comparison checks every cleaned row including text, labels and
metadata, all submitted CSV tables, the five selected configurations, the
default, and the four fitted TF-IDF vocabularies and IDFs. Numerical comparisons use `atol=1e-8, rtol=1e-7` except for the explicitly reported fresh-fit SVM variation described below. Original text and integer outcomes must match. Timings are freshly measured, not expected to equal historical timings.
The rebuild checks the PR export pipeline hashes against the applicable
selection manifest for each fit. Serialized Joblib and Arrow hashes can differ
across platforms even when the resulting classifications agree.

A compact receipt from an actual completed run is committed at
`outputs/reproducibility/full_source_rebuild.json`. CI repeats the rebuild from
an empty directory and preserves the full receipt and logs as a workflow
artifact. Logs may contain source-message examples; their source terms remain
those documented in `THIRD_PARTY_DATA_NOTICES.md`.

The original supplementary bigram correction occurred after the original Test
evaluation, as disclosed in the report and AI log. This later reconstruction
runs those fixed Validation experiments before its single Test evaluation; it
does not rewrite the original chronology or authorize tuning on Test.

## Fresh fitting versus replaying a frozen model

The four vectorizer vocabularies/IDFs and all 4,710 discrete Test outcomes are checked. Candidate selection, confusion counts, class metrics and the other methods' numerical results must agree. For a freshly refitted primal LinearSVC (`dual=False`, `tol=1e-4`), platform-dependent stopping can change raw margins and consequently AP/PR slightly. The receipt reports both AP values, maximum Test/Validation margin differences and solver iteration counts. Those fresh-fit SVM quantities are not asserted numerically identical; each saved AP/PR curve is instead independently verified against its own fitted pipeline. Error identities, ranking, texts, labels and subgroup counts must still agree. Original frozen-model inference keeps its strict original 1e-8/1e-7 replay tolerance. No historical scores or figures are replaced to conceal a difference.
