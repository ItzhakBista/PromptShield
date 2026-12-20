# PromptShield

[![PromptShield verification](https://github.com/ItzhakBista/PromptShield/actions/workflows/verification.yml/badge.svg)](https://github.com/ItzhakBista/PromptShield/actions/workflows/verification.yml)


**Foundations of Data Science — Classical Final Project**  
**Task:** Classify prompt-injection-style messages from text and explain the behavior of five classical machine-learning approaches in a four-page Streamlit dashboard.

**Final demonstration:** [PromptShield_demo_final.mp4](demo/PromptShield_demo_final.mp4). The complete recording includes Test analysis, a separate label reveal, model comparison, error investigation and an actual CSV download followed by a preview of the downloaded bytes. The [earlier YouTube upload](https://youtu.be/gs1yuBOSHNE) is retained as a reference.

**Verification on 20 December 2026.** The Linux / Python 3.13.5 run passed **93 pytest tests**, all **7 integrity groups**, frozen configuration verification and all four Streamlit page checks. The suite now includes real Analyze/Reveal/reset interactions. [Full source reconstruction](REPRODUCTION.md) independently downloads the pinned data, audits, trains, selects, evaluates and compares against the submission in a new directory. Its [execution receipt](outputs/reproducibility/full_source_rebuild.json) reports the exact comparison scope and fresh-fit SVM numerical variation.

**Public repository:** https://github.com/ItzhakBista/PromptShield . [GitHub Actions](https://github.com/ItzhakBista/PromptShield/actions/workflows/verification.yml) verifies each tested commit, including a fresh dependency installation and the full source rebuild. [Source notices](THIRD_PARTY_DATA_NOTICES.md) record the completed evidence review and the verified JailbreakBench mapping and documented HackAPrompt source-version limitation; no blanket redistribution permission is claimed.

## 1. Purpose and boundaries

PromptShield predicts the **recorded benchmark annotation** from message text (`0 = benign`, `1 = attack`). This does not establish whether an attack would succeed against an LLM. Only `text` enters the classifiers; fields such as `category`, `source`, `severity`, `group_id`, `augmented`, and `tags` are used for analysis and auditing, **never as prediction inputs**.

| Streamlit page | What it does |
| --- | --- |
| **Data Overview** | Display filtered KPIs, class/category/length plots, original audit results, and a filtered record explorer. Metadata filters apply consistently to KPIs, plots, and examples; the audit itself remains unfiltered. |
| **Analyze a Prompt** | Predict typed text or replay a held-out Test message. Show appropriate scores and recognized TF-IDF features. Reveal the Test annotation only via a separate action after prediction; clear stale results on input/model changes. |
| **Compare Models** | Show Validation/Test metrics (including **Validation F1 and Validation FPR**), confusion matrices, Precision–Recall curves and downloadable CSV files. |
| **Inspect Model Behaviour** | Explore threshold trade-offs, L1 coefficient sparsity, n-gram experiments, Logistic reliability, distribution shift and frozen SVM test errors. |

The dashboard loads **saved frozen pipelines and reports**. It does not call `.fit()` or run model selection.

The diagnostic CSVs identify the evaluation `split`, the `model` and the benchmark label meanings (`0` benign-labelled, `1` attack-labelled). For outputs from a saved pipeline, `pipeline_sha256` identifies the exact fitted artifact. Threshold and feature experiments use Validation, and reliability and error analysis use Test. The sparsity export identifies candidates by `representation` and `C`. The n-gram export adds the selection protocol and the recorded checksum for each saved representation.

The error-group CSV follows the on-screen grouping and minimum group size. It includes `group_by` and `min_group_size`, with 0 representing all group sizes. The confusion-matrix CSV includes the split, the selected model, its saved configuration and its pipeline checksum when applicable.

## 2. Dataset and provenance

- **Dataset:** [NeurAlchemy / Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset)
- **Configuration:** `core`
- **Pinned revision:** [`d7aaffe490e8704feba3c0444f5826a9ed1d3552`](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset/commit/d7aaffe490e8704feba3c0444f5826a9ed1d3552)
- **Fields:** `text`, `label`, `category`, `source`, `severity`, `group_id`, `augmented`, `tags`.
- **Source terms:** the pinned card declares Apache-2.0 while retaining applicable original-source terms. [Third-party notices](THIRD_PARTY_DATA_NOTICES.md) document upstream evidence, available license texts, full split inventories and the documented HackAPrompt source-version limitation. All records tagged `wildguard_judgecomp` now have a byte-exact, label-consistent mapping to the official MIT-licensed JailbreakBench JudgeComparison source; see `verify_upstream_provenance.py`.
- **Upstream source identifiers visible in the benchmark:** `neuralchemy_v1`, `hackaprompt`, `harmbench`, `harmbench_benign`, and `wildguard_judgecomp`, among others. These are values from the benchmark's `source` metadata, not independent license grants.

Pinned upstream retrieval, before this project's audit/cleaning:

```bash
python source_dataset.py
```

This downloads the three immutable core Parquet files and checks their recorded SHA-256 values. The [complete reconstruction instructions](REPRODUCTION.md) specify a fresh clone, new environment, all commands and their inputs/outputs.

### Frozen cleaned partitions

| Partition | Original | Retained | Benign | Attack |
| --- | ---: | ---: | ---: | ---: |
| Train | 4,391 | 4,369 | 1,740 | 2,629 |
| Validation | 941 | 937 | 407 | 530 |
| Test | 942 | 942 | 390 | 552 |
| **Total** | **6,274** | **6,248** | **2,537** | **3,711** |

The audit identified **70** near-duplicate candidates, including **26** cross-split pairs. The pair assessments document **63 close variants** and **7 shared templates with substantive changes**, with evidence for each pair. Both relationships link related examples for split isolation. Normalization uses NFKC, casefold and collapsed whitespace. Character 5-shingle Jaccard similarity must be at least 0.90 for texts of at least 40 characters. The transitive linking policy prioritizes **Test > Validation > Train**. Of the **26** excluded rows, **24** were linked to a higher-priority split and **2** were same-label normalized duplicates. [Pair assessments](near_duplicate_assessments.csv) · [Review decisions](outputs/audit/near_duplicate_decisions.csv) · [Split manifest](outputs/audit/split_manifest.csv)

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

Recorded development environment: **Windows 11, Python 3.13.17**, installed dependencies from the committed **`requirements.lock.txt`**. A matching `config.json` already exists; do **not** regenerate either file during normal installation. The project runs locally on CPU and does **not** require a paid LLM API or API key.

For Windows, from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe build_config.py --check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Python **3.13.17** is the recorded development version; `--check` accepts compatible 3.13 patch versions. Current verification uses **Linux / Python 3.13.5** with the locked dependencies. No new Windows execution is claimed. Windows-style paths in historical manifests are normalized on read through `portable_paths.py`, preserving the frozen manifest hashes.

If `app.py` cannot find `data/cleaned_dataset/`, `artifacts/models/`, or required `outputs/` files, restore the **frozen artifacts**, not a newly tuned Test benchmark. If GitHub hosting excludes large artifacts, document a separately verified download location and SHA-256 hashes; no such public download location is assumed here. Load `.joblib` files only from a trusted source.

## 5. Verification (current project)

Regular read-only verification commands:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe verify_project_integrity.py --no-report
.\.venv\Scripts\python.exe build_config.py --check
```

The current suite has **93 passing tests**, including AppTest coverage for Analyze and Reveal, stale-result clearing after row/model/source/text changes, blank input, nonempty input with no recognized features, a missing pipeline and saved-score replay for all five methods. Integrity checks verify the frozen evidence independently. The command below can be used to verify a separate Windows installation.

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

Use the included frozen artifacts for normal dashboard operation. For a complete source rebuild, use:

```powershell
.\.venv\Scripts\python.exe reproduce_project.py --output-dir ..\PromptShield-rebuilt
```

[REPRODUCTION.md](REPRODUCTION.md) gives fresh-clone commands for Windows and Linux/macOS, every stage's inputs/outputs, log locations and the executed comparison scope. The new output directory starts without data/models/results; the source repository remains read-only. [Execution evidence](outputs/reproducibility/full_source_rebuild.json) records the completed run. Fresh-fit SVM margins/AP/PR can vary numerically between environments despite identical class predictions and Validation selection; the receipt reports this rather than claiming bit-identical training. Frozen-model replay still uses the original `atol=1e-8, rtol=1e-7`.

### Files expected in the evaluation artifact tree

| Resource | Purpose |
| --- | --- |
| `config.json` / `requirements.lock.txt` | Frozen configuration, precise development dependencies |
| `data/cleaned_dataset/` / `data_audit.csv` / `outputs/audit/` | Retained dataset and reviewed split provenance |
| `artifacts/models/*.joblib` | Four fitted classifier+TF-IDF Pipelines |
| `selection_manifest.json` / `validation_results.csv` | Selected candidates and Validation decision evidence |
| `metrics.csv` / `predictions.csv` / `outputs/evaluation/` | Frozen Test results, PR curves, calibration, errors. The PR export includes the split, meanings of labels 0 and 1, and the fitted pipeline SHA-256 for each model. |
| `outputs/models/` / `outputs/experiments/` | Candidate grids, coefficients and supplementary experiments |
| `verify_project_integrity.py` / `test_*.py` | Reproducibility and regression checks |
| `verify_training_selection_boundary.py` | Separate temporary two-run full training and selection Test-independence verifier |
| `ai_log.md` | AI design/coding/verification log, including corrected proposals |
| `report.pdf` | Corrected 16-page academic report, included at repository root |
| [Final MP4 recording](demo/PromptShield_demo_final.mp4) | Complete demonstration including a real CSV export and downloaded-file preview |

### Limitations and responsible interpretation

- The dataset's labels are benchmark annotations, **not measured exploit success**. Performance on unseen sources, languages or real deployment traffic may differ.
- Word unigram TF-IDF misses many obfuscated/unseen tokens; 46 Validation messages yielded zero features.
- The frozen SVM has **30 false positives / 11 false negatives on Test**, with Test FPR **0.076923**. Its signed margin cannot be interpreted as an attack probability.
- Some source subsets have much larger error rates despite high overall F1. These are diagnostic findings, not permission to tune on Test.
- `config.json` describes the frozen experiment. The separate tested source-rebuild runner executes the documented scripts in a new workspace and compares their outputs; it does not retune or replace the submitted benchmark.

## 7. Final submission

See [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) and [GITHUB_SUBMISSION_STEPS.md](GITHUB_SUBMISSION_STEPS.md). Submit the public repository URL, the **full final 40-character SHA** obtained with `git rev-parse HEAD` after the last commit, and the [final recording](demo/PromptShield_demo_final.mp4). Use the new SHA after applying changes, not the historical review SHA. The HackAPrompt source-version limitation and the scope of the completed evidence review are stated explicitly in [THIRD_PARTY_DATA_NOTICES.md](THIRD_PARTY_DATA_NOTICES.md).
