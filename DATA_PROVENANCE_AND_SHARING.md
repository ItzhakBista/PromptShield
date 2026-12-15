# Dataset provenance and source-terms review

Reviewed 15 December 2026. The repository is already public; no different repository or visibility change is prescribed here.

- Source: NeurAlchemy (2026), *Prompt Injection and Jailbreak Detection Dataset*, https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset .
- Configuration: `core`; revision `d7aaffe490e8704feba3c0444f5826a9ed1d3552`.
- [Pinned README](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset/blob/d7aaffe490e8704feba3c0444f5826a9ed1d3552/README.md): declares Apache-2.0 and states that original sources may retain their terms, with redistribution under Apache-2.0 where compatible.
- Actual pinned core files: 4,391 Train, 941 Validation and 942 Test. The card also contains older descriptive totals; imported counts are measured from these files.
- Cleaning: 26 exclusions using documented related-message isolation; 6,248 unchanged message texts retained. Membership/reasons are in outputs/audit/.
- Retrieval: source_dataset.py verifies the three immutable file SHA-256 checksums. REPRODUCTION.md documents the complete tested reconstruction.

[THIRD_PARTY_DATA_NOTICES.md](THIRD_PARTY_DATA_NOTICES.md) records source counts for all splits, upstream references, observed terms, citations and remaining source mapping. Available Apache and HarmBench MIT license texts are preserved in third_party_licenses/. The machine-readable review is outputs/provenance/source_terms_review.json.

The public-evidence review has been performed. It has not established the original collection/version for `wildguard_judgecomp`, or resolved the merged-card versus official-card HackAPrompt license discrepancy. Those external facts require authoritative source mapping or rights-holder clarification. A checklist edit, generic license text or public visibility cannot supply a missing permission grant. No terms for an unrelated collection are substituted.

Source records and excerpts retain their source terms. This update does not alter the scientific corpus, labels or frozen Test results. Original software licensing is a separate question.
