# Third-party data attribution and terms evidence

Evidence review: 15 December 2026. Repository visibility: public. Observed declarations below are distinguished from unverified source mappings; this document is not a blanket permission grant.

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
| WildGuard / JudgeComparison | Current merged card says Research without an exact originating collection/license URI. [Official WildGuardMix card](https://huggingface.co/datasets/allenai/wildguardmix/blob/main/README.md), visible revision d29c47f, declares ODC-BY and an access agreement. | WildGuardMix is a candidate reference, not a proven mapping for these 298 rows. Its terms are not asserted to cover unidentified JudgeComparison material. |

## Citations and linked terms

- HarmBench: Mantas Mazeika et al. (2024), *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal*, https://arxiv.org/abs/2402.04249 and https://github.com/centerforaisafety/HarmBench .
- HackAPrompt: Sander Schulhoff et al. (2023), *Ignore This Title and HackAPrompt: Exposing Systemic Vulnerabilities of LLMs Through a Global Prompt Hacking Competition*, https://arxiv.org/abs/2311.16119 . This citation does not identify which collection/version the aggregator used.
- WildGuard: *WildGuard: Open One-stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs*, https://arxiv.org/abs/2406.18495 .
- Candidate WildGuardMix terms: https://opendatacommons.org/licenses/by/1-0/ and https://allenai.org/responsible-use.pdf . These describe that named resource, not a confirmed grant for every merged wildguard_judgecomp row.
- The official HackAPrompt card itself supplies a license declaration, not an identified copyright-holder notice for the aggregator's unknown version. No generic MIT notice with invented ownership is substituted.

## Precise unresolved fact

Closing source-specific authorization requires an authoritative originating collection/version and mapping for wildguard_judgecomp, plus the correct HackAPrompt collection/version and actual terms/notices. No new permission was obtained and no gated data access agreement was accepted on the owner's behalf.

Machine-readable evidence and notice hashes: outputs/provenance/source_terms_review.json. Source texts occur in the clean dataset and some audit, EDA, evaluation and report excerpts. Historical Git commits can also contain them; deleting only a current-tree file would not remove historical copies.
