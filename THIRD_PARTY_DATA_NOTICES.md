# Third-party dataset notices — verification in progress

> **Status: public repository; source-specific redistribution rights have NOT been independently verified as of 2026-12-15.**
> This file supplies source attribution and research references; it is not a license grant, proof of permission, or legal opinion. The project owner made the GitHub repository public on 2026-12-15. This action does not itself establish rights to redistribute the included third-party texts.

## Primary curated dataset

- **NeurAlchemy — Prompt Injection & Jailbreak Detection Dataset**, `core` configuration.
- Source: https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset
- Exact imported revision: https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset/commit/d7aaffe490e8704feba3c0444f5826a9ed1d3552
- Repository metadata: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
- **Change notice:** PromptShield performs a separate, documented cross-split audit and removal of 26 records, retaining 6,248 records; it adds no license rights to the underlying texts. The full cleaning and split provenance is in `outputs/audit/` and `README.md`.

Citation:

> NeurAlchemy (2026), *Prompt Injection and Jailbreak Detection Dataset*, Hugging Face, https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset .

## Source components named by the primary dataset card

| Component/source label | Source and publicly documented terms | Required follow-up |
| --- | --- | --- |
| NeurAlchemy original and handcrafted negatives (`original`, `neuralchemy_v1` where applicable) | Primary dataset lists Apache-2.0; exact mapping/ownership must be confirmed | Preserve Apache notices, attribution and alteration notice; confirm source ownership. |
| HackAPrompt (`hackaprompt`) | Primary dataset says CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), but the [official HackAPrompt dataset card](https://huggingface.co/datasets/hackaprompt/hackaprompt-dataset) identifies MIT (https://opensource.org/licenses/MIT). A separate official Pliny dataset uses CC BY 4.0. | Identify **which collection and version** supplied these rows; comply with its actual terms, preserve creator/license notices and citations. |
| HarmBench goals and benign counterparts (`harmbench`, `harmbench_benign`) | Primary card says MIT; [upstream HarmBench LICENSE](https://github.com/centerforaisafety/HarmBench/blob/main/LICENSE) is MIT, Copyright (c) 2024 centerforaisafety. | Confirm actual rows and carry the required upstream license/copyright notice for redistributed material. |
| WildGuard / JudgeComparison (`wildguard_judgecomp`) | Primary dataset card states **“Research”**, without an explicit source-specific redistribution grant. The potentially related [AllenAI WildGuardMix dataset](https://huggingface.co/datasets/allenai/wildguardmix) states ODC-BY (https://opendatacommons.org/licenses/by/1-0/) and is **gated**, requiring acceptance of AI2 Responsible Use Guidelines. | **BLOCKER**: confirm which original WildGuard/JudgeComparison resource each row came from; verify actual applicable license, access conditions, redistribution rights and any required notices or obtain a written grant from an authorized rights holder. Do not assume the WildGuardMix license covers unidentified JudgeComparison rows or supersedes an access agreement. |

The `source` field in a merged dataset is **provenance metadata, not a permission grant**. The upstream repository's top-level Apache-2.0 tag does not, by itself, establish that it can relicense independently sourced data.

### Evidence that the uncertain subset is included in this project

The frozen Test diagnostics in `outputs/evaluation/default_error_groups.csv` contain **43 test rows** with source `wildguard_judgecomp` (30 benign labels, 13 attack labels). `outputs/evaluation/default_top_test_errors.csv` includes text-bearing examples from that subset. This is **Test only**; it does not measure the number of such rows in Train or Validation.

Potential redistribution surfaces in this repository include:

- `data/cleaned_dataset/` (retained raw source messages);
- `outputs/audit/` (potential record excerpts);
- text-bearing `outputs/eda/`, `outputs/evaluation/`, `predictions.csv` and report excerpts where present.

## Publication decision

**The repository has been made public by its owner. Outstanding source-identification and permission questions above remain unresolved in this review; public availability is not proof of redistribution rights.** A private course submission, if necessary, must also comply with any actual access/use restrictions; private visibility alone does not grant redistribution rights.

For ODC-BY-covered material, attribution/license URI and original notices must accompany publicly conveyed databases or derived databases; see https://opendatacommons.org/licenses/by/1-0/ . For MIT-covered material, retain applicable license and copyright notices; see https://opensource.org/license/mit . For CC BY 4.0-covered material, provide credit, a license link and an indication of changes, as applicable.

This repository does not assert a single permissive license for all third-party data or any right to sublicense upstream texts. Software licensing for PromptShield's original code is independent of third-party dataset rights.

## Outstanding questions for NeurAlchemy / original rightsholder

1. What is the **exact originating dataset, version, publisher, row mapping and license** for `wildguard_judgecomp` (including the “JudgeComparison” part)?
2. Does the authorized rights holder permit **rehosting the original and cleaned prompt texts** (in a publicly accessible GitHub repository), including their inclusion in saved analysis CSVs and examples?
3. Does use of the WildGuardMix source, if confirmed, require acceptance of AI2 Responsible Use Guidelines, and would those conditions allow public redistribution?
4. Which exact HackAPrompt dataset/version was used, and why does the merged card list CC BY 4.0 when the original HackAPrompt dataset card lists MIT?
5. Are there additional source notices, copyright statements, downstream restrictions, or model-artifact distribution conditions to preserve?

Written, source-specific clarification and retained copies/links to the relevant original licenses are the condition for closing this review.
