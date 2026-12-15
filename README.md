# PromptShield

[![PromptShield verification](https://github.com/ItzhakBista/PromptShield/actions/workflows/verification.yml/badge.svg)](https://github.com/ItzhakBista/PromptShield/actions/workflows/verification.yml)


**Foundations of Data Science — Classical Final Project**  
**Task:** Classify prompt-injection-style messages from text and explain the behavior of five classical machine-learning approaches in a four-page Streamlit dashboard.

**Video demonstration:** [Watch the PromptShield demo on YouTube (3:23)](https://youtu.be/gs1yuBOSHNE). The recording demonstrates Test-message analysis with a separate label reveal, frozen-model comparison, an error example, and CSV export. Confirm that the video's YouTube visibility allows the course assessor to watch it without signing in.

> **Verification status (29 November 2026):** The final independent review of `PromptShield(3).zip` reported **73 pytest tests passing**, **7/7 integrity groups**, config PASS, **4/4 Streamlit AppTest pages** and a full isolated two-workspace Train/Validation/Test-independence replay PASS under Linux / Python 3.13.5. The project owner also confirmed successful local tests. The most recent separately documented Windows clean-copy test in the supplied records predates the final changes; rerun it on this exact packaged copy before making a new Windows clean-install claim.

**Repository visibility (15 December 2026):** This repository is **public**. Its public status reflects the project owner's choice, not an independently verified authorization to redistribute all third-party dataset records; see [third-party data notices](THIRD_PARTY_DATA_NOTICES.md).

**GitHub Actions clean-checkout verification (15 December 2026):** A fresh Ubuntu runner using Python 3.13 and the committed `requirements.lock.txt` successfully installed the project and passed `pip check`, **73/73 pytest tests**, **7/7 artifact integrity groups**, `build_config.py --check`, the Streamlit four-page smoke test, and `git_preflight.py`. See the [passing workflow run](https://github.com/ItzhakBista/PromptShield/actions/runs/49561319602). This does not independently resolve third-party dataset redistribution rights.

## 1. Purpose and boundaries

PromptShield predicts the **recorded benchmark annotation** from message text (`0 = benign`, `1 = attack`). This does not establish whether an attack would succeed against an LLM. Only `text` enters the classifiers; fields such as `category`, `source`, `severity`, `group_id`, `augmented`, and `tags` are used for analysis and auditing, **never as prediction inputs**.

| Streamlit page | What it does |
| --- | --- |
| **Data Overview** | Display filtered KPIs, class/category/length plots, original audit results, and a filtered record explorer. Metadata filters apply consistently to KPIs, plots, and examples; the audit itself remains unfiltered. |
| **Analyze a Prompt** | Predict typed text or replay a held-out Test message. Show appropriate scores and recognized TF-IDF features. Reveal the Test annotation only via a separate action after prediction; clear stale results on input/model changes. |
| **Compare Models** | Show Validation/Test metrics (including **Validation F1 and Validation FPR**), confusion matrices, Precision–Recall curves and downloadable CSV files. |
| **Inspect Model Behaviour** | Explore threshold trade-offs, L1 coefficient sparsity, n-gram experiments, Logistic reliability, distribution shift and frozen SVM test errors. |

The dashboard loads **saved frozen pipelines and reports**. It does not call `.fit()` or run model selection.

## 2. Dataset and provenance

- **Dataset:** [NeurAlchemy / Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset)
- **Configuration:** `core`
- **Pinned revision:** [`d7aaffe490e8704feba3c0444f5826a9ed1d3552`](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset/commit/d7aaffe490e8704feba3c0444f5826a9ed1d3552)
- **Fields:** `text`, `label`, `category`, `source`, `severity`, `group_id`, `augmented`, `tags`.
- **Dataset card licensing:** the source dataset card identifies an Apache-2.0 repository-level license, but source-specific redistribution is **not yet cleared**. Review [Third-party data notices](THIRD_PARTY_DATA_NOTICES.md) and [Data provenance and sharing](DATA_PROVENANCE_AND_SHARING.md) before making the repository public or sharing the raw records. The unresolved `wildguard_judgecomp` subset is present in frozen Test data; a top-level license tag is not an independent permission grant.
- **Upstream source identifiers visible in the benchmark:** `neuralchemy_v1`, `hackaprompt`, `harmbench`, `harmbench_benign`, and `wildguard_judgecomp`, among others. These are values from the benchmark's `source` metadata, not independent license grants.

Pinned upstream retrieval (this fetch **does not** apply this project's deduplication/audit decisions):

```python
from datasets import load_dataset
raw = load_dataset(
    "neuralchemy/Prompt-injection-dataset",
    "core",
    revision="d7aaffe490e8704feba3c0444f5826a9ed1d3552",
)
```

### Frozen cleaned partitions

| Partition | Original | Retained | Benign | Attack |
| --- | ---: | ---: | ---: | ---: |
| Train | 4,391 | 4,369 | 1,740 | 2,629 |
| Validation | 941 | 937 | 407 | 530 |
| Test | 942 | 942 | 390 | 552 |
| **Total** | **6,274** | **6,248** | **2,537** | **3,711** |

The audit identified **70** reviewed near-duplicate candidate pairs (including **26** cross-split pairs). Normalization uses NFKC, casefold and collapsed whitespace; 5-character shingles and a Jaccard threshold of at least 0.90 apply to texts of at least 40 characters. Transitive linked families are isolated by split priority **Test > Validation > Train**. Cleaning excluded **26** records: **24** linked to a higher-priority split and **2** same-label normalized duplicates. Conflicting labels in related templates were not silently changed. Evidence: `data_audit.csv`, `outputs/audit/split_manifest.csv`, `outputs/audit/near_duplicate_decisions.csv`, and audit scripts.

Under the main unigram representation, **46/937** Validation messages produce zero recognized TF-IDF features, and all 46 carry recorded label 1. This is an important representation limitation, not a reason to delete or relabel records.

## 3. Frozen modeling protocol

The primary comparison uses identical **word-unigram TF-IDF** fitted exclusively on Train: `lowercase=True`, `ngram_range=(1,1)`, `max_features=10000`, `min_df=2`, `norm='l2'`, smoothed IDF and the usual two-or-more-character word tokenization. Train yields **2,925 features**. Each trained classifier is stored alongside its fitted vectorizer in a `Pipeline`.

| Method | Validation-selected configuration | Decision rule | Score |
| --- | --- | --- | --- |
| Majority baseline | Train majority class = 1 | Constant 1 | None |
| Multinomial Naive Bayes | `alpha=0.1` | Class-1 score `>= 0.50` | Uncalibrated probability estimate |
| L1 Logistic Regression | `C=5.0` | Class-1 score `>= 0.50` | Uncalibrated probability estimate |
| Linear SVM | `C=10.0` | Signed margin `>= 0` | Margin **not** a probability |
| Random Forest | `n_estimators=120`, `max_depth=None`, `min_samples_leaf=1` | Class-1 score `>= 0.50` | Uncalibrated probability estimate |

Candidate selection: maximum **unrounded Validation positive-class F1**, then lower Validation FPR, then predeclared candidate order. Across methods, final tie order: Majority, Naive Bayes, Logistic, SVM, Random Forest. The frozen dashboard default is **Linear SVM, C=10.0**, documented in `selection_manifest.json` with model-file SHA-256 digests.

### Frozen benchmarks

| Model | Validation F1 | Validation FPR | Test F1 | Test FPR | Test AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.722563 | 1.000000 | 0.738956 | 1.000000 | N/A |
| Multinomial NB | 0.949772 | 0.110565 | 0.954386 | 0.112821 | 0.989449 |
| L1 Logistic | 0.956279 | 0.076167 | 0.962298 | 0.066667 | 0.994825 |
| **Linear SVM (default)** | **0.958449** | 0.083538 | 0.963491 | 0.076923 | 0.988507 |
| Random Forest | 0.957875 | 0.095823 | **0.964664** | 0.087179 | **0.995455** |

Although Random Forest has the highest **Test** F1, SVM remains the default because it was selected from Validation **before** evaluating Test. Test was not used to tune the models, thresholds, or default after that selection.

Additional analysis includes: a Logistic Validation threshold sweep (21 thresholds plus a distinct `flag none`), L1 sparsity curves, unigram/bigram comparison, Train-derived length bins and total variation distance (~0.02125), Logistic Test Brier score (~0.032742), ten-bin reliability, PR curves/AP, and error analyses by source, category and length.

**N-gram correction disclosure:** the initial exploratory bigram comparison held `C=5.0` fixed. A later supplementary script (`repair_ngram_grid.py`) performed **independent Validation C selection** for unigram and unigram+bigram representations using the same five-C grid. Both independently selected `C=5.0`; Validation F1 values were **0.956279** and **0.958217** respectively. The supplementary correction happened **after the original frozen Test evaluation**. It was never used to change the main models or their default, and should not be misrepresented as an earlier preregistered selection.

## 4. Runtime and installation

Development and verified clean-copy environment: **Windows 11, Python 3.13.17**, installed dependencies from the committed **`requirements.lock.txt`**. A matching `config.json` already exists; do **not** regenerate either file during normal installation. The project runs locally on CPU and does **not** require a paid LLM API or API key.

For Windows, from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe build_config.py --check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Python **3.13.17** is the recorded development patch version. The updated `--check` accepts compatible Python 3.13 patch versions while retaining the original record. The final independent strict review installed the same 64 locked packages under **Linux / Python 3.13.5** and passed **73 tests**, all integrity/config checks, four Streamlit AppTest pages and the full Test-boundary replay. This supports cross-platform operation for the paths exercised, but does not establish all visual browser or upstream network-retrieval behavior. The most recent individually documented Windows clean-copy output in the supplied records predates the final patches; rerun on this copy before claiming a new Windows clean-install PASS. Windows-style paths in older manifests are normalized **on read** via `portable_paths.py`; original manifest hashes remain unchanged.

If `app.py` cannot find `data/cleaned_dataset/`, `artifacts/models/`, or required `outputs/` files, restore the **frozen artifacts**, not a newly tuned Test benchmark. If GitHub hosting excludes large artifacts, document a separately verified download location and SHA-256 hashes; no such public download location is assumed here. Load `.joblib` files only from a trusted source.

## 5. Verification (current project)

Regular verification commands (rerun after this patch):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe verify_project_integrity.py --no-report
.\.venv\Scripts\python.exe build_config.py --check
```

**Latest independent review (29 November 2026):** **73/73 pytest tests PASS** under Linux / Python 3.13.5, **7/7 integrity groups PASS**, configuration PASS, four Streamlit AppTest pages PASS and the complete isolated Test-independence training/selection replay PASS. The user also reported successful local tests. Earlier Windows clean-copy output (61 tests) is historical and should not be presented as a final 73-test Windows clean-install run without a new execution on this exact package. The test suite covers frozen inference, the real six-message fixture, portable paths, UI rendering, reliability-bin boundaries, safe cache isolation and the threshold CLI.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\verify_clean_install.ps1
```

### Isolated, independent Train/Validation/Test boundary replay

This additional, **explicit and slower** verification executes the **real** `baseline.py`, `naive_bayes.py`, `logistic_regression.py`, `linear_svm.py`, `random_forest.py` and `select_default_model.py` **twice** in disposable temporary workspaces. Train and Validation are shared without alteration; every Test text and label is changed after freezing the split. The verifier checks the fitted TF-IDF vocabulary and IDF, learned estimator parameters (including every Random Forest tree), the Validation candidate tables, and the final selected default. It does **not** train or rewrite any models in the original project. Only an independent JSON verification report is added on success.

```powershell
.\.venv\Scripts\python.exe verify_training_selection_boundary.py
```

Expected final status (only if the command actually succeeds):
`=== FULL TRAINING TEST-BOUNDARY CHECK: PASS ===`.
The separate threshold-sweep regression runs the actual CLI with a temporary output directory, without overwriting the frozen `outputs/experiments/` files. To run it manually with your own temporary output location:

```powershell
.\.venv\Scripts\python.exe logistic_threshold_sweep.py --output-dir .\tmp_threshold_verify
```

The manual command above writes **only** to the specified directory, which can be deleted after validation. Do not rerun training or Test evaluation in the repository root to investigate benchmark results.

## 6. Reproduction and scientific provenance

This project contains two distinct workflows:

1. **Frozen-artifact replay** (recommended for evaluation): install the pinned environment, load the original cleaned dataset, saved Pipelines and CSVs, run integrity tests and Streamlit. No training or model selection is performed.
2. **Development-history scripts** (for research reproduction in a separate workspace only): inspect the pinned source, audit duplicate families and create the reviewed split, fit five text-only models using Train, select on Validation, execute supplementary experiments, then evaluate frozen models on Test once. These scripts are **not** a validated one-command rebuild; steps such as `finalize_data_audit.py` depend on previously created and reviewed audit files.

Main script chain: `explore_dataset.py` → `data_audit.py` / `review_near_duplicates.py` → `finalize_data_audit.py` → `eda.py` / `inspect_tfidf.py` → `baseline.py`, `naive_bayes.py`, `logistic_regression.py`, `linear_svm.py`, `random_forest.py` → `select_default_model.py` → `logistic_threshold_sweep.py`, `logistic_feature_experiments.py`, `repair_ngram_grid.py` → `evaluate_frozen_models.py`. The one-time Test evaluation must **not** be rerun or overwritten to tune parameters.

### Files expected in the evaluation artifact tree

| Resource | Purpose |
| --- | --- |
| `config.json` / `requirements.lock.txt` | Frozen configuration, precise development dependencies |
| `data/cleaned_dataset/` / `data_audit.csv` / `outputs/audit/` | Retained dataset and reviewed split provenance |
| `artifacts/models/*.joblib` | Four fitted classifier+TF-IDF Pipelines |
| `selection_manifest.json` / `validation_results.csv` | Selected candidates and Validation decision evidence |
| `metrics.csv` / `predictions.csv` / `outputs/evaluation/` | Frozen Test results, PR curves, calibration, errors |
| `outputs/models/` / `outputs/experiments/` | Candidate grids, coefficients and supplementary experiments |
| `verify_project_integrity.py` / `test_*.py` | Reproducibility and regression checks |
| `verify_training_selection_boundary.py` | Separate temporary two-run full training and selection Test-independence verifier |
| `ai_log.md` | AI design/coding/verification log, including corrected proposals |
| `report.pdf` | Corrected 16-page academic report, included at repository root |
| [Demo recording on YouTube](https://youtu.be/gs1yuBOSHNE) | About 3 minutes (3:23); linked for submission; assessor access should be checked |

### Limitations and responsible interpretation

- The dataset's labels are benchmark annotations, **not measured exploit success**. Performance on unseen sources, languages or real deployment traffic may differ.
- Word unigram TF-IDF misses many obfuscated/unseen tokens; 46 Validation messages yielded zero features.
- The frozen SVM has **30 false positives / 11 false negatives on Test**, with Test FPR **0.076923**. Its signed margin cannot be interpreted as an attack probability.
- Some source subsets have much larger error rates despite high overall F1. These are diagnostic findings, not permission to tune on Test.
- `config.json` documents the frozen experiment; old development scripts do not all consume it as a unified input. A clean-copy *artifact replay* is not a from-scratch training proof. The independent two-workspace boundary replay checks training/selection independence, but does not recreate the original audit or change the frozen Test benchmark.

## 7. Submission checklist

- [x] Corrected academic [`report.pdf`](report.pdf) included (16 pages; four course-required parts).
- [x] [`ai_log.md`](ai_log.md), frozen models, scores and scientific outputs included.
- [x] Latest independent review: 73 tests, 7 integrity groups, config, 4 AppTest pages, training/Test-independence replay PASS.
- [x] Fresh GitHub checkout verification in GitHub Actions: dependencies, 73 tests, 7 integrity groups, config and all four Streamlit pages PASS ([run evidence](https://github.com/ItzhakBista/PromptShield/actions/runs/49561319602)).
- [ ] Resolve upstream-data terms before external sharing/publication; see [`DATA_PROVENANCE_AND_SHARING.md`](DATA_PROVENANCE_AND_SHARING.md).
- [x] Add a demonstration recording link: [YouTube video](https://youtu.be/gs1yuBOSHNE) (assessor playback/access still to be verified).
- [x] GitHub repository is public: https://github.com/ItzhakBista/PromptShield .
- [ ] Submit the final full Git commit SHA and verify that the course assessor can open the repository and YouTube demonstration.
- [ ] Confirm the redistribution terms of third-party records. The repository is public, but source-specific permission has not been independently established; see [`THIRD_PARTY_DATA_NOTICES.md`](THIRD_PARTY_DATA_NOTICES.md).

See [`GITHUB_SUBMISSION_STEPS.md`](GITHUB_SUBMISSION_STEPS.md) for detailed instructions and run `git_preflight.py` before committing.
