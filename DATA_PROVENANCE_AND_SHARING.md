# Dataset provenance and source-terms review

Reviewed 15 December 2026. The repository is already public; no different repository or visibility change is prescribed here.

- Source: NeurAlchemy (2026), *Prompt Injection and Jailbreak Detection Dataset*, https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset .
- Configuration: `core`; revision `d7aaffe490e8704feba3c0444f5826a9ed1d3552`.
- [Pinned README](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset/blob/d7aaffe490e8704feba3c0444f5826a9ed1d3552/README.md): declares Apache-2.0 and states that original sources may retain their terms, with redistribution under Apache-2.0 where compatible.
- Actual pinned core files: 4,391 Train, 941 Validation and 942 Test. The card also contains older descriptive totals; imported counts are measured from these files.
- Cleaning: 26 exclusions using documented related-message isolation; 6,248 unchanged message texts retained. Membership/reasons are in outputs/audit/.
- Retrieval: source_dataset.py verifies the three immutable file SHA-256 checksums. REPRODUCTION.md documents the complete tested reconstruction.

[THIRD_PARTY_DATA_NOTICES.md](THIRD_PARTY_DATA_NOTICES.md) records source counts for all splits, upstream references, observed terms, citations and remaining source mapping. Available Apache and HarmBench MIT license texts are preserved in third_party_licenses/. The machine-readable review is outputs/provenance/source_terms_review.json.

The `wildguard_judgecomp` question is resolved for the actual records: all 300 raw texts and labels match the official MIT-licensed JailbreakBench JudgeComparison file, including all 298 retained rows. The original MIT notice and a per-record cryptographic proof are included. Run `python verify_upstream_provenance.py` to reproduce the verification.

The exact historical HackAPrompt collection/revision remains unverified. The official 2023 dataset declares MIT; the separate Pliny collection declares CC BY 4.0. These available declarations and the source-version limitation are documented. The owner elected to skip optional maintainer correspondence; no inquiry was sent and none is pending. Correspondence is not a stated course requirement. No unverified license substitution or new permission grant is asserted.

Source records and excerpts retain their source terms. This update does not alter the scientific corpus, labels or frozen Test results. Original software licensing is a separate question.
