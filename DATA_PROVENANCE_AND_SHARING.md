# Dataset provenance and redistribution review

**Status: access/redistribution terms must be confirmed before public release.**
This document provides source attribution and an outstanding compliance checklist; it is **not** a legal opinion or a permission grant.

## Primary source

- NeurAlchemy, **Prompt Injection & Jailbreak Detection Dataset**, `core` configuration.
- Pinned revision: `d7aaffe490e8704feba3c0444f5826a9ed1d3552`.
- Dataset card: https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset
- Revision: https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset/commit/d7aaffe490e8704feba3c0444f5826a9ed1d3552
- Declared repository license: Apache-2.0.
- Suggested bibliographic citation (from the dataset card): NeurAlchemy (2026), *Prompt Injection and Jailbreak Detection Dataset*, Hugging Face.

## Upstream components and conditions

The primary dataset card distinguishes original content from material derived from other collections. These source-specific descriptions are **not** all equivalent to the top-level Apache-2.0 label.

| Source named by the primary dataset card | License/usage summary **on that card** | Action |
| --- | --- | --- |
| NeurAlchemy original content and hand-crafted hard negatives | Apache-2.0 | Retain attribution and any notices |
| HackAPrompt competition | CC BY 4.0 (as described by primary card) | Confirm which original contest dataset/version was incorporated and provide required attribution |
| HarmBench goals and benign counterparts | MIT (as described by primary card) | Preserve attribution and any applicable license text |
| WildGuard / JudgeComparison | **Research** (no explicit universal redistribution grant specified in primary card) | Verify primary upstream terms and whether raw rows may be rehosted on GitHub |

The precise upstream records and their original licenses were **not independently matched row by row** in this preparation step. A public GitHub release of `data/cleaned_dataset/` and text-bearing audit/result CSVs should wait until these checks are resolved. The academic report contains a small number of illustrative samples; confirm their appropriate citation/use as well.

## Recommended submission approach

1. Start with a **private** review repository and grant the assessor access if acceptable to the course. Private access does not remove the need to follow data-source terms.
2. Before distributing source messages, confirm upstream terms—especially the WildGuard/JudgeComparison subset—and any attributions/notices. If permissions are insufficient, exclude the underlying records and provide a lawful reproducible retrieval/audit workflow, **then test that workflow on a fresh clone**. Excluding the dataset without a working setup will make the Streamlit app non-runnable.
3. Avoid declaring all dataset records or the entire repository to be your original Apache-2.0-licensed work. A project-wide LICENSE for original code is a separate choice by the code author.
4. Once the screencast is recorded, link or include it in README, according to the course requirements.

## Evidence that is not a license clearance

The pinned dataset's declared `apache-2.0` tag and the successful project tests establish source identification and technical reproducibility, **not** that every third-party source may be redistributed under the same terms.

## Verification update — 2026-12-15

**Current state: owner made the repository public on 2026-12-15; independent source-specific redistribution clearance remains incomplete.** An expanded, evidence-linked source analysis is maintained in [THIRD_PARTY_DATA_NOTICES.md](THIRD_PARTY_DATA_NOTICES.md).

- The primary NeurAlchemy dataset card lists `WildGuard / JudgeComparison` as **Research**, with no exact originating dataset, version, per-row rights statement or general public rehosting permission. The frozen PromptShield Test error-group summary contains 43 rows from `wildguard_judgecomp` (30 benign, 13 attack), so this uncertainty applies to material actually present in the repository.
- [AllenAI WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix) identifies an **ODC-BY** database license, but access to its dataset requires acceptance of [AI2 Responsible Use Guidelines](https://allenai.org/responsible-use.pdf). The PromptShield row source has **not** been verified as identical to WildGuardMix or its terms. A label of “Research” cannot be unilaterally replaced by ODC-BY.
- The source-card description of **HackAPrompt** as **CC BY 4.0** differs from the [official HackAPrompt dataset](https://huggingface.co/datasets/hackaprompt/hackaprompt-dataset) marked **MIT**; the exact imported collection/version must be established.
- [HarmBench's upstream license](https://github.com/centerforaisafety/HarmBench/blob/main/LICENSE) is MIT (Copyright 2024 centerforaisafety). Publication will need to carry any relevant license/copyright notices; this research summary does not replace them.

**Action required to complete option A:** obtain exact source mapping and source-specific authorization or documented applicable public redistribution terms for `wildguard_judgecomp`, then include the notices demanded by each verified upstream license. A response from the aggregating dataset author alone is insufficient if they lack authority to relicense third-party data. The repository is already public; publishing it has not supplied the missing evidence of downstream redistribution rights.
