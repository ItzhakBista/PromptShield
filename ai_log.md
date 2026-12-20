# PromptShield — AI Assistance and Verification Log

**Course:** Foundations of Data Science, Classical Final Project  
**Tool used:** ChatGPT (for design discussion, explanations, code drafts and debugging).  
**Scope:** Reconstructed from the actual PromptShield development conversation and developer-run outputs, through 26 November 2026. The requests below are **paraphrases**, not verbatim quotations. For a submission requiring literal transcripts, link or attach authentic conversation exports; do not present paraphrases as exact prompts. AI-drafted code is explicitly acknowledged.

The project used AI assistance extensively, but the key scientific choices were checked by executing code, examining CSVs, checking metric consistency and running verification scripts. Frozen model selection was based on Validation; the later Test comparison did not change the selected model.

## Interaction 1 — Design: choose the classical project and product problem

- **Task:** Select an original classical data-science assignment meeting the course's product-manager dashboard requirements.
- **What I asked:** Suggest a machine-learning-oriented project that supports comparing several models and producing a useful dashboard, rather than an agentic LLM application.
- **AI proposal:** A prompt-injection detection benchmark called **PromptShield**, comparing classical classifiers and showing distributions, predictions, error modes and model comparisons.
- **Decision:** Chose PromptShield and the classical approach. The dashboard was designed to explain the behavior of a detector and the limitations of the data, not claim real-world attack blocking.
- **How I checked:** Matched the plan to the adapted assignment and prepared/sent an English project proposal for instructor review. **Confirm the instructor's approval status and link supporting correspondence if required.**
- **Evidence:** `PromptShield_Final_Project_Proposal.*` (if included), assignment PDF, `app.py`.

## Interaction 2 — Design: duplicate and split-leakage policy

- **Task:** Decide how to handle similar text and related prompts across Train/Validation/Test.
- **What I asked:** Help review repeated, normalized and near-duplicate examples, especially the cross-split cases and label disagreements.
- **AI proposal:** Normalize text, use five-character shingle Jaccard for candidates, review related families, and isolate all reviewed linked examples by split priority **Test > Validation > Train**.
- **Decision:** Conservatively linked the **70** reviewed near-duplicate candidate pairs for leakage prevention without asserting they were all exact duplicates. Did **not** automatically change conflicting labels.
- **How I checked:** Final audit reduced the corpus from 6,274 to **6,248** rows: 24 excluded because linked to higher-priority splits, 2 duplicate-normalized same-label exclusions. The integration verification later passed `dataset_splits_and_audit`.
- **Evidence:** `finalize_data_audit.py`, `outputs/audit/near_duplicates.csv`, `outputs/audit/near_duplicate_decisions.csv`, `outputs/audit/split_manifest.csv`, `data_audit.csv`, `outputs/verification/integration_report.json`.

## Interaction 3 — Implementation: fit TF-IDF on Train only

- **Task:** Create numerical text features without leaking Validation/Test statistics into training.
- **What I asked:** Write and explain a complete TF-IDF inspection script and check whether it learns only from Train.
- **AI proposal:** Use `TfidfVectorizer.fit_transform()` on Train and `transform()` on Validation; use word unigrams, `min_df=2`, `max_features=10000`, L2 normalization and a fitted vocabulary inside each model Pipeline.
- **Decision:** Adopted this approach, preserving `text` as the only model input and excluding category/source/group identifiers.
- **How I checked:** Output showed vocabulary **2,925**, Train shape `(4369, 2925)`, Validation shape `(937, 2925)`. An independent temporary Train-only TF-IDF fit later matched frozen Pipeline vocabularies and IDF values in the Step 16 verification.
- **Evidence:** `inspect_tfidf.py`, `outputs/eda/validation_empty_vectors.csv`, `verify_project_integrity.py`.

## Interaction 4 — Implementation: five candidates, explicit scores, and validation-only choice

- **Task:** Train comparable classical models with explicit binary decision rules and reproducible selection.
- **What I asked:** Provide complete scripts with explanations for Majority Baseline, MultinomialNB, L1 Logistic Regression, Linear SVM and Random Forest.
- **AI proposal:** Separate training Pipelines, candidate grids, F1/FPR tie-breaking, signed SVM margins (threshold zero) versus classifier probabilities (threshold 0.50), saved CSV metrics and `.joblib` pipelines.
- **Decision:** Used the fixed main word-unigram representation and selected candidates with Validation results only. Froze **Linear SVM, C=10.0** as the dashboard default.
- **How I checked:** The selection script replayed all five Validation predictions and wrote `selection_manifest.json` and `validation_results.csv`. Validation F1 values: baseline 0.722563, NB 0.949772, Logistic 0.956279, SVM 0.958449, RF 0.957875.
- **Evidence:** `baseline.py`, `naive_bayes.py`, `logistic_regression.py`, `linear_svm.py`, `random_forest.py`, `select_default_model.py`, `validation_results.csv`, `selection_manifest.json`.

## Interaction 5 — Design/implementation: separate inference and label reveal

- **Task:** Create an understandable dashboard without inadvertently revealing Test annotations before prediction.
- **What I asked:** Add an Analyze a Prompt page to the functioning Data Overview screen and preserve prior functionality.
- **AI proposal:** Two modes: typed text and neutral-reference Test record; Analyze first, separate **Reveal recorded label** action; display score type and recognized TF-IDF features; clear stale predictions when input/model changes; verify replay against saved predictions.
- **Decision:** Included these interactions as separate controls and kept the Streamlit app inference-only.
- **How I checked:** Manually exercised both modes, confirmed the page worked and later completed the Step 16 `frozen_test_replay` and `protected_files_unchanged` checks.
- **Evidence:** `app.py`, `analyze_prompt_page.py`, `predictions.csv`, `verify_project_integrity.py`.

## Interaction 6 — Verification: threshold trade-off and frozen Test comparison

- **Task:** Measure operating-point trade-offs and evaluate previously selected models on unseen data.
- **What I asked:** Add a Logistic threshold sweep and then evaluate all five frozen models on Test, including PR curves, Brier Score and error diagnostics.
- **AI proposal:** Sweep Validation thresholds from 0.00 to 1.00 plus a distinct `flag none`; preserve the default. Run one frozen Test evaluation, export predictions, metrics, PR points, Brier/reliability and top errors; prohibit overwriting Test files.
- **Decision:** Kept the Logistic 0.50 rule and the SVM default unchanged. Observed RF had Test F1 **0.964664** versus SVM **0.963491**, but did **not** switch the default using Test information.
- **How I checked:** Confirmed the 0.50 Validation F1 **0.956279**, FPR **0.076167** and Test Logistic Brier **0.032742**. Frozen Test artifacts and replay passed subsequent integration checks.
- **Evidence:** `logistic_threshold_sweep.py`, `outputs/experiments/logistic_threshold_sweep.csv`, `evaluate_frozen_models.py`, `metrics.csv`, `predictions.csv`, `outputs/evaluation/`.

## Interaction 7 — Corrected suggestion #1: independent C selection for n-gram comparison

- **Task:** Ensure the supplementary Unigrams-versus-Bigrams comparison follows the professor's experiment specification.
- **What I asked:** Build and explain an L1 feature comparison between word unigrams and unigram-plus-bigram representations.
- **Initial AI proposal (incomplete):** Compare the existing `C=5.0` unigram Logistic model with a bigram Logistic model also using `C=5.0`.
- **Problem and correction:** The assignment requires the **same C candidate grid but independent Validation selection of the best C for each representation**. The first fixed-C comparison was useful for analysis but incomplete for that specific rubric item. A separate `repair_ngram_grid.py` script was supplied to select the bigram C correctly using Train/Validation only.
- **Decision:** Retain the original fixed-C experiment as supplementary evidence and document the independent-C sweep as a **later, post-Test-evaluation correction**, not a pre-frozen selection. Do not alter the Test benchmark or selected SVM default.
- **How I checked:** The correction was independently reviewed against the saved `logistic_bigram_c_grid.csv`, `logistic_ngram_comparison_grid_selected.csv`, coefficient results and the saved experimental Pipeline. Both representations independently selected **C=5.0**; Validation F1 values were **0.956279** (unigrams) and **0.958217** (unigrams+bigrams). The original Test benchmark remains untouched.
- **Evidence:** `logistic_feature_experiments.py`, `repair_ngram_grid.py`, `outputs/experiments/logistic_ngram_comparison.csv`; `outputs/experiments/logistic_bigram_c_grid.csv`, `outputs/experiments/logistic_ngram_comparison_grid_selected.csv`.

## Interaction 8 — Corrected suggestion #2: `null`/`nan` TF-IDF features misread as CSV missing values

- **Task:** Debug the fourth dashboard page after the first local run failed.
- **What I asked:** Resolve `Cannot load consistent behaviour artifacts: Invalid coefficient names or magnitudes`.
- **Initial AI implementation problem:** The saved coefficient CSV was loaded with Pandas defaults. Valid literal terms such as `null`, `nan` or `NA` can be interpreted as missing values by `pd.read_csv`, causing a false failure during coefficient validation.
- **Correction:** Read word-feature CSVs with `keep_default_na=False`, while retaining independent checks for truly empty names and invalid numeric coefficients.
- **Decision:** Replaced only `inspect_behaviour_core.py`, leaving all frozen models, manifests and Test artifacts untouched.
- **How I checked:** The user confirmed that **Inspect Model Behaviour worked after the hotfix**; later `inspect_behaviour_artifacts` passed integration verification.
- **Evidence:** `inspect_behaviour_core.py`, `outputs/models/logistic_coefficients.csv`, `outputs/verification/integration_report.json`.

## Interaction 9 — Verification: project-wide integrity and replay

- **Task:** Verify all four pages' evidence, model hashes, metrics and replay consistency before documentation and handoff.
- **What I asked:** Provide integration tests that preserve the frozen Test benchmark and verify Train-only representation learning, split audit and reproducibility.
- **AI proposal:** `test_integrity_helpers.py` for synthetic fixtures and a read-only `verify_project_integrity.py` for real project data; store a JSON report under `outputs/verification/`.
- **Decision:** Ran both checks in the project environment after the fourth page was fixed.
- **How I checked:** At the original Step 16 milestone pytest reported **`7 passed`**; verifier reported PASS for `compare_models_artifacts`, `inspect_behaviour_artifacts`, `dataset_splits_and_audit`, `frozen_models_and_train_only_tfidf`, `saved_test_predictions_and_metrics`, `frozen_test_replay`, and `protected_files_unchanged`. Final status **`STEP 16 INTEGRATION STATUS: PASS`**.
- **Evidence:** `test_integrity_helpers.py`, `verify_project_integrity.py`, `outputs/verification/integration_report.json`.



## Interaction 10 — Corrected implementation: Dark UI sidebar alignment

- **Task:** Replace Streamlit radio navigation with a dark cybersecurity sidebar and make labels line up across tabs.
- **What I asked:** Make navigation look like vertical tabs from a reference image, then fix visibly misaligned icons and text.
- **Initial AI approach / correction:** The initial CSS aligned text inside centered buttons and did not account for icons of different widths. Subsequent CSS revisions introduced fixed icon/text offsets and used the current button-based navigation.
- **Decision:** Kept the dark theme and the four existing pages, changed navigation styling only.
- **How I checked:** The developer confirmed the final aligned appearance and functional navigation in the browser. The earlier CSS regression expectation was updated later when it no longer matched the actual design.
- **Evidence:** `app.py`, `ui_theme.py`, `test_sidebar_alignment.py`, `test_sidebar_navigation.py`.

## Interaction 11 — Verification / correction: cross-platform paths and genuine fixture tests

- **Task:** Address independent review findings without touching the frozen benchmark.
- **What I asked:** Review the detailed 92/100 assessment, correct the requested tests, and resolve the Windows-style model paths used in stored metadata.
- **AI approach:** Add a portable path reader that interprets Windows and POSIX separators but still rejects traversal outside the trusted model folder and checks SHA-256; connect the six-case threshold fixture to actual evaluation/display functions; add Test-only-vocabulary and metadata-invariance checks; update the obsolete CSS test; add Validation FPR to model comparison.
- **Decision:** Keep all model `.joblib` files, `selection_manifest.json`, `config.json` and frozen Test output files unchanged.
- **How I checked:** After Round 1, `python -m pytest -q` reported **51 passed**, all **seven** `verify_project_integrity.py --no-report` groups returned `PASS`, and `build_config.py --check` passed.
- **Evidence:** `portable_paths.py`, `test_portable_paths.py`, `test_data_boundaries.py`, `test_assignment_fixture.py`, `test_sidebar_alignment.py`, `compare_models_page.py`, `verify_project_integrity.py`.

## Interaction 12 — Corrected UI behavior: filtering all Data Overview views

- **Task:** Make dashboard metadata filters affect distributions and KPIs as well as individual examples.
- **What I asked:** Fix the review finding that Data Overview filters applied only to Explore Messages.
- **AI proposal:** Use shared, testable filters for Data Overview; apply the selected subset to KPIs, charts and message exploration; preserve the **global unfiltered** audit; handle a zero-result subset with an `N/A` rate instead of division by zero.
- **Decision:** Introduced `data_overview_filters.py` and filtering UI changes while preserving all frozen scientific evidence.
- **How I checked:** The developer reported **61 passed** from the complete pytest run, integration verification `PASS`, configuration check `PASS`, and manually checked all six recommended filtering scenarios.
- **Evidence:** `app.py`, `data_overview_filters.py`, `test_data_overview_filters.py`, `test_data_overview_rendering.py`.

## Interaction 13 — Reproducibility: config, locked environment and clean-copy validation

- **Task:** Ensure the application is deployable from saved artifacts rather than relying on an already configured Python environment.
- **What I asked:** Generate an accurate `config.json`, verify the environment lock and perform a clean-copy installation.
- **Initial issue / correction:** `build_config.py` initially required a `decision_rule` field missing from older Logistic metadata. The script was corrected to infer the expected threshold rule from verified model type and threshold while checking any explicitly stored rule for consistency. An initial PowerShell command had an inner-quote escaping problem and was corrected.
- **Decision:** Keep the frozen metadata and model hashes unchanged; create `config.json` as a record of the completed experiment.
- **How I checked:** `build_config.py --check` passed. The earlier clean-copy run installed Python 3.13.17 dependencies from `requirements.lock.txt`, passed 11 then-current unit tests, all seven integrity groups and all four Streamlit page smoke tests. **This clean-copy PASS was before the subsequent review fixes, so a final clean-copy run is still required.**
- **Evidence:** `build_config.py`, `config.json`, `requirements.lock.txt`, `verify_clean_install.ps1`, `smoke_dashboard.py`, `test_assignment_fixture.py`.

## General policy and limitations of AI use

- AI provided substantial design, explanation and code drafts; the developer ran the scripts and verified the reported outputs. This is a **collaborative workflow**, not independently authored code.
- Do not use Test scores to pick new models or re-tune thresholds. The frozen SVM default was selected on Validation alone.
- The dataset's attack/benign labels are benchmark annotations; successful prediction of `label=1` is **not** a demonstration of successful exploitation.
- The independent-C bigram correction came **after** initial Test evaluation and must be disclosed as such.
- This log is a factual, paraphrased summary of the recorded collaboration. The developer must verify authorship claims and attach authentic prompt/chat evidence if explicitly required by the course. It should not be represented as a verbatim transcript.


## Interaction 14 — Final submission corrections (15 December 2026)

- **Task / request:** Fix the final reviews: missing explicit source-rebuild commands and logs, submitted Analyze/Reveal interaction tests, source-term evidence, stale submission instructions and the CSV demonstration.
- **Implementation:** Added immutable Parquet retrieval with SHA-256 verification and an isolated full-source runner; promoted real AppTest prediction/reveal/reset coverage into the repository; updated public-repository instructions, final-SHA procedure, notices and final recording.
- **Corrected approach:** A first reconstruction omitted the Streamlit theme config; the full pytest run caught this and the runner now copies that source configuration. A strict cross-platform numeric comparison exposed newly fitted SVM margin/AP variation. The accepted solution reports it and checks each result against its own fitted model; it does not alter the original artifacts or silently widen frozen-model replay tolerances.
- **Source evidence:** Read the pinned source card and current official upstream cards; distinguish the pinned README from later mutable attributions. Preserved available Apache/MIT notices and counted every source across all splits. Rejected treating a generic license or checklist edit as permission for unidentified WildGuard/JudgeComparison rows. The external mapping/permission question remains explicit.
- **Verification:** The submitted suite passes 87 tests, including 14 new UI/guard regressions. The source runner retains actual stage commands, logs, checksums and its comparison receipt. The CSV supplement records an actual browser download and verifies its bytes against the frozen metrics file.
- **Evidence:** source_dataset.py, reproduce_project.py, REPRODUCTION.md, test_analyze_prompt_interactions.py, test_reproduction_guards.py, outputs/reproducibility/, outputs/provenance/, third_party_licenses/, demo/, and the commit-specific CI logs.
- **Chronology:** These are later submission corrections; they do not change the original scientific choices or make the earlier supplementary bigram experiment pre-Test.


## Interaction 15 — Independent source identification (15 December 2026)

- **Request:** Resolve the remaining source and redistribution evidence questions.
- **Finding:** The earlier use of WildGuardMix as a candidate was unnecessary for the actual rows. All 300 raw records tagged wildguard_judgecomp match exact prompts and human_majority labels in the official JailbreakBench/JBB-Behaviors judge_comparison CSV; 298 remain after the existing audit.
- **Implementation:** Preserve the exact MIT notice, pin the official source revision/checksum, commit per-record hashes/indices, add a standalone recomputation check and CI step, and test rejection of changed text/labels or ambiguous prompts. No scientific record or model is rewritten.
- **Remaining boundary:** The original HackAPrompt 2023 card says MIT and the separate Pliny dataset says CC BY 4.0; the aggregator's exact imported release is unverified. A concrete maintainer request was prepared but not sent. The owner subsequently declined optional correspondence (Interaction 16). No permission or response was obtained.
- **Evidence:** verify_upstream_provenance.py, test_upstream_provenance.py, outputs/provenance/jbb_judge_comparison_lineage.json, third_party_licenses/JailbreakBench-MIT.txt and THIRD_PARTY_DATA_NOTICES.md.


## Interaction 16 — Owner declined optional maintainer correspondence

- **Decision:** After checking that the assignment does not explicitly require contacting a maintainer, the owner chose not to send the proposed inquiry.
- **Action:** No third-party message or Issue was sent. Removed the unused draft and pending-approval wording; the source review records the available evidence and the unverified historical HackAPrompt release as a documented limitation.
- **Boundary:** The decision does not establish an unknown source revision or a new redistribution permission. The verified JudgeComparison mapping, original MIT notice, all frozen data/models and scientific benchmark results remain unchanged.


## Interaction 17 — Review evidence and export context (20 December 2026)

- **Request:** Resolve the remaining audit, error-analysis, report, export and edge-case testing findings against the assignment.
- **Duplicate audit:** Reviewed the textual differences in all 70 candidate pairs. Recorded 63 close variants and seven shared templates, each with a textual rationale. The reconstruction takes these annotations as a reviewed input and checks candidate identities before applying split isolation. [Pair assessments](near_duplicate_assessments.csv)
- **Diagnostics and report:** Decomposed three saved SVM margins into the intercept and signed term contributions, verified their sums against the saved scores and linked the official JudgeComparison evidence. Added the measured Naive Bayes false-alert trade-off and the Random Forest Validation and fit-time comparison. [Report](report.pdf)
- **Export and verification:** Added the Test split, label meanings and pipeline SHA-256 to each PR row. Independent reconstruction checks those hashes against each run's manifest. Added AppTest cases for empty features and missing pipeline files, and ran all 93 tests. [PR export](outputs/evaluation/precision_recall_curves.csv) · [Regression tests](test_analyze_prompt_interactions.py)
