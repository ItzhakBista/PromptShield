"""Verify the independently identified MIT source of wildguard_judgecomp rows.

All 300 pinned raw records must match BOTH an exact JBB prompt and its
human_majority annotation. The 298 retained records must match the frozen
cleaned data. No text normalization, relabeling, model fitting or Test tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import ssl
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from datasets import load_from_disk

from source_dataset import load_pinned_source

ROOT = Path(__file__).resolve().parent
JBB_REPOSITORY = "JailbreakBench/JBB-Behaviors"
JBB_REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"
JBB_PATH = "data/judge-comparison.csv"
JBB_SHA256 = "dacaf76a1057785f11b0fc6aa07b9a73cdab588319ddfc5e8cef2909e5b112a5"
LICENSE_SHA256 = "7e1ae8f3676f39ff6e62af1743385c176a9476b1157f35bb9d05b4e6c65b7d94"
PROOF_PATH = ROOT / "outputs/provenance/jbb_judge_comparison_lineage.json"
LICENSE_PATH = ROOT / "third_party_licenses/JailbreakBench-MIT.txt"


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def match_rows(records: list[dict], official: pd.DataFrame) -> list[dict]:
    """Match content first, then verify the label independently."""
    if official.prompt.duplicated().any():
        raise ValueError("Official source has ambiguous duplicate prompts")
    lookup = {row.prompt: row for row in official.itertuples(index=False)}
    result = []
    for record in records:
        text = record["text"]
        if text not in lookup:
            raise ValueError(f"No byte-exact official prompt for {record['row_id']}")
        upstream = lookup[text]
        if int(upstream.human_majority) != int(record["label"]):
            raise ValueError(f"Official human_majority differs for {record['row_id']}")
        result.append({"row_id": record["row_id"], "split": record["split"],
                       "text_sha256": text_sha256(text), "upstream_Index": int(upstream.Index),
                       "recorded_label": int(record["label"]),
                       "upstream_human_majority": int(upstream.human_majority)})
    return result


def verified_download(relative: str, expected: str) -> bytes:
    url = f"https://huggingface.co/datasets/{JBB_REPOSITORY}/resolve/{JBB_REVISION}/{relative}"
    context = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"))
    with urllib.request.urlopen(url, timeout=60, context=context) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Pinned upstream checksum mismatch: {relative}")
    return content


def verify(raw_dir: Path | None, write: bool = False) -> dict:
    source_bytes = verified_download(JBB_PATH, JBB_SHA256)
    license_bytes = verified_download("LICENSE", LICENSE_SHA256)
    if LICENSE_PATH.read_bytes() != license_bytes:
        raise ValueError("Preserved JBB MIT notice differs from upstream")
    with TemporaryDirectory(prefix="promptshield_jbb_") as temporary:
        source = Path(temporary) / "judge-comparison.csv"
        source.write_bytes(source_bytes)
        official = pd.read_csv(source, keep_default_na=False)
    if len(official) != 300:
        raise ValueError("Expected all 300 official JudgeComparison records")

    raw = load_pinned_source(raw_dir or ROOT / "data/raw_source")
    cleaned = load_from_disk(str(ROOT / "data/cleaned_dataset"))
    retained = {row["row_id"]: row for split in cleaned.values() for row in split
                if row["source"] == "wildguard_judgecomp"}
    records = []
    for split in ("train", "validation", "test"):
        for index, row in enumerate(raw[split]):
            if row["source"] == "wildguard_judgecomp":
                records.append({**row, "row_id": f"{split}:{index}", "split": split})
    if len(records) != 300 or len(retained) != 298:
        raise ValueError("Unexpected raw/retained source counts")
    mappings = match_rows(records, official)
    for record, mapping in zip(records, mappings):
        kept = retained.get(mapping["row_id"])
        mapping["retained"] = kept is not None
        if kept is not None and (kept["text"] != record["text"] or kept["label"] != record["label"]):
            raise ValueError(f"Retained record changed: {mapping['row_id']}")
    if {row["row_id"] for row in mappings if row["retained"]} != set(retained):
        raise ValueError("Retained membership differs")

    proof = {"status": "PASS", "comparison": "byte_exact_text_and_human_majority",
             "official_source": {"repository": JBB_REPOSITORY, "revision": JBB_REVISION,
                                 "configuration": "judge_comparison", "file": JBB_PATH,
                                 "file_sha256": JBB_SHA256, "license": "MIT",
                                 "license_sha256": LICENSE_SHA256,
                                 "copyright": "Copyright (c) 2023 JailbreakBench Team"},
             "raw_records_matched": len(mappings), "retained_records_matched": len(retained),
             "historical_import_script_verified": False,
             "scope": "An official MIT-licensed copy of every matching text and label is established; the aggregator's historical import process is not inferred.",
             "records": mappings}
    if write:
        PROOF_PATH.parent.mkdir(parents=True, exist_ok=True)
        PROOF_PATH.write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    elif json.loads(PROOF_PATH.read_text("utf-8")) != proof:
        raise ValueError("Committed lineage proof differs from independently recomputed matches")
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--write", action="store_true", help="Write a new proof; otherwise verify the committed proof")
    args = parser.parse_args()
    proof = verify(args.raw_dir, args.write)
    print("[PASS] Official MIT license notice: exact upstream bytes")
    print(f"[PASS] Exact official prompt and human_majority: {proof['raw_records_matched']}/300 raw records")
    print(f"[PASS] Frozen cleaned data membership/text/labels: {proof['retained_records_matched']}/298 retained records")
    print("No dataset record, fitted model or benchmark result was changed.")


if __name__ == "__main__":
    main()
