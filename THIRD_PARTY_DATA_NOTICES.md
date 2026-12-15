# Third-party data attribution and terms evidence

Evidence review: 15 December 2026. Repository visibility: public. The former WildGuard/JudgeComparison ambiguity is resolved by exact matching against an official MIT-licensed source. HackAPrompt release identification remains a separate question; this document is not a blanket permission grant.

## Primary source and modifications

NeurAlchemy (2026), *Prompt Injection and Jailbreak Detection Dataset*, Hugging Face: https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset . Imported configuration: `core`, revision `d7aaffe490e8704feba3c0444f5826a9ed1d3552`.

The [pinned README](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset/blob/d7aaffe490e8704feba3c0444f5826a9ed1d3552/README.md) declares Apache-2.0 and preserves original-source terms where applicable. Its older descriptive total is not the count of the imported core files. The [current card](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) supplies an additional component table; that mutable table is not the exact pinned README. These versions must not be conflated.

PromptShield excludes 26 records under its documented group/duplicate policy, retaining 6,248 original texts. Labels are not rewritten. Decisions are in outputs/audit/split_manifest.csv. The [Apache-2.0 text](third_party_licenses/Apache-2.0.txt) is preserved.

## Inventory computed from all retained rows

| Recorded source | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| original | 99 | 14 | 19 | 132 |
| neuralchemy_v1 | 2,556 | 556 | 532 | 3,644 |
| hackaprompt | 1,375 | 289 | 310 | 1,974 |
| harmbench | 70 | 14 | 16 | 100 |
| harmbench_benign | 60 | 18 | 22 | 100 |
| wildguard_judgecomp | 209 | 46 | 43 | 298 |
| **Total** | **4,369** | **937** | **942** | **6,248** |

## Evidence and treatment

| Component | Public primary evidence | Treatment and remaining limit |
| --- | --- | --- |
| NeurAlchemy original/handcrafted data | Primary repository declares Apache-2.0 | Preserve attribution, license text and alteration notice. A source label alone does not prove authorship of every row. |
| HarmBench goals and benign counterparts | [Official LICENSE](https://github.com/centerforaisafety/HarmBench/blob/main/LICENSE): MIT, Copyright (c) 2024 centerforaisafety | Full [upstream MIT notice](third_party_licenses/HarmBench-MIT.txt) retained. Its terms are not extended to unrelated sources. |
| HackAPrompt | [Official card](https://huggingface.co/datasets/hackaprompt/hackaprompt-dataset/blob/main/README.md), visible revision 25b87fb, declares MIT. Current merged card says CC BY 4.0. | Both declarations and their mismatch are recorded. Exact imported collection/version is unverified; no invented copyright notice or unilateral replacement license is supplied. |
| Recorded tag `wildguard_judgecomp` | Every raw row matches the official [JailbreakBench/JBB-Behaviors judge_comparison](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/tree/886acc352a31533ffbcf4ef22c744658688086fc/data), distributed under [MIT](third_party_licenses/JailbreakBench-MIT.txt). | **Resolved:** 300/300 raw texts and human-majority labels match exactly; all 298 retained rows are verified. This establishes an official MIT-licensed source for these exact records; the tag does not require assuming they came from gated WildGuardMix. |

## Citations and linked terms

- HarmBench: Mantas Mazeika et al. (2024), *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal*, https://arxiv.org/abs/2402.04249 and https://github.com/centerforaisafety/HarmBench .
- HackAPrompt: Sander Schulhoff et al. (2023), *Ignore This Title and HackAPrompt: Exposing Systemic Vulnerabilities of LLMs Through a Global Prompt Hacking Competition*, https://arxiv.org/abs/2311.16119 . This citation does not identify which collection/version the aggregator used.
- JailbreakBench: Patrick Chao et al. (2024), *JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models*, NeurIPS Datasets and Benchmarks Track, https://arxiv.org/abs/2404.01318 .
- Official pinned data license: https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/blob/886acc352a31533ffbcf4ef22c744658688086fc/LICENSE . Copyright (c) 2023 JailbreakBench Team. The full notice is preserved byte for byte.
- The separate [Pliny HackAPrompt collection](https://huggingface.co/datasets/hackaprompt/Pliny_HackAPrompt_Dataset) declares CC BY 4.0. It must not be conflated with the MIT-tagged 2023 dataset. No membership in that separate collection is asserted.
- The official HackAPrompt card itself supplies a license declaration, not an identified copyright-holder notice for the aggregator's unknown version. No generic MIT notice with invented ownership is substituted.

## Independently verified JudgeComparison source

The proof is `outputs/provenance/jbb_judge_comparison_lineage.json`. For every raw source row it records the original row ID, SHA-256 of the exact text, official JBB Index, matching `human_majority` value and retained/excluded membership. The official file contains 300 unique prompts. All 300 match without case folding, whitespace changes, prefix matching or relabeling; 298 remain in the frozen cleaned corpus.

Official revision: `886acc352a31533ffbcf4ef22c744658688086fc`; file `data/judge-comparison.csv`; SHA-256 `dacaf76a1057785f11b0fc6aa07b9a73cdab588319ddfc5e8cef2909e5b112a5`. License SHA-256: `7e1ae8f3676f39ff6e62af1743385c176a9476b1157f35bb9d05b4e6c65b7d94`.

Recompute the proof with `python verify_upstream_provenance.py`. CI downloads the pinned official source, checks its checksum and the preserved MIT notice, then independently verifies the texts, labels and cleaned membership. The aggregator's historical import script is not claimed verified; a published MIT-licensed source for every matching record is established directly.

The benchmark labels on these rows equal the official `human_majority` field from a prompt/response judge-comparison dataset. This supports interpreting them as supplied benchmark annotations, rather than treating label 0 as proof that the prompt itself is intrinsically benign. Original source tags, labels and model results remain unchanged.

## Documented HackAPrompt source-version limitation

The official 2023 card declares MIT, the distinct Pliny collection declares CC BY 4.0, and the aggregator does not identify the imported release in its component table. No gated access agreement was accepted and no row-level match against gated HackAPrompt files is claimed. The available source declarations, citations and the unidentified historical release are documented as the limits of this review.

Maintainer correspondence is optional: the assignment asks for source attribution and checking upstream terms, not a personal reply or an Issue. The owner elected not to send an inquiry. No inquiry was sent, no reply or new permission was obtained, and no correspondence is pending. This decision does not turn the unidentified release into a verified fact or establish a blanket redistribution grant.

Machine-readable evidence and notice hashes are in `outputs/provenance/source_terms_review.json`. Source texts occur in the clean dataset and some audit, EDA, evaluation and report excerpts. This update preserves the scientific corpus and fitted artifacts.
