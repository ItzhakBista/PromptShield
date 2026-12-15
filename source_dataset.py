"""Download and verify the exact core source files; no Hub client is required.

The checksums below were measured on the pinned upstream files, not on the
cleaned submission. This avoids environment-specific Hub/SOCKS dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import ssl
import urllib.request
from pathlib import Path

DATASET_ID = "neuralchemy/Prompt-injection-dataset"
REVISION = "d7aaffe490e8704feba3c0444f5826a9ed1d3552"
SOURCE_FILES = {
    "train": (4391, "c0724f8e00eebb65c001be9ba94291d1608e5da0374012e53dfd4077c5f92558"),
    "validation": (941, "bbd417bfd0df1553dd769e814a0b62ca58ad5b1d08d153c90f66937a4af74deb"),
    "test": (942, "fb5432035fdd8453d61f6593bfe78ee2970403c5ea59959b642a6708e2bef670"),
}
EXPECTED_COLUMNS = {"text", "label", "category", "source", "severity", "group_id", "augmented", "tags"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_source(destination: Path) -> dict:
    """Reuse only verified files; never silently replace a mismatching input."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    receipt = {"dataset": DATASET_ID, "configuration": "core", "revision": REVISION, "files": {}}
    context = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"))
    for split, (count, expected) in SOURCE_FILES.items():
        filename = f"{split}-00000-of-00001.parquet"
        path = destination / filename
        url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/core/{filename}"
        if not path.exists():
            # Keep partial downloads away from the verified file names.
            temporary = path.with_suffix(".parquet.part")
            try:
                with urllib.request.urlopen(url, timeout=60, context=context) as response:
                    temporary.write_bytes(response.read())
                if sha256(temporary) != expected:
                    raise ValueError(f"Source checksum mismatch: {split}")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        if sha256(path) != expected:
            raise ValueError(f"Source checksum mismatch: {path}; use a fresh directory")
        receipt["files"][split] = {"filename": filename, "url": url, "sha256": expected,
                                    "bytes": path.stat().st_size, "expected_rows": count}
    (destination / "source_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def load_pinned_source(destination: Path | None = None):
    from datasets import Dataset, DatasetDict

    destination = Path(destination or os.environ.get("PROMPTSHIELD_RAW_DIR", "data/raw_source"))
    receipt = download_source(destination)
    splits = {}
    for split, metadata in receipt["files"].items():
        data = Dataset.from_parquet(str(destination / metadata["filename"]))
        if len(data) != metadata["expected_rows"] or set(data.column_names) != EXPECTED_COLUMNS:
            raise ValueError(f"Unexpected source schema or row count: {split}")
        splits[split] = data
    return DatasetDict(splits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("data/raw_source"))
    args = parser.parse_args()
    data = load_pinned_source(args.destination)
    print(json.dumps({"revision": REVISION, "rows": {s: len(d) for s, d in data.items()}}, indent=2))
    print("All three pinned source SHA-256 checks passed.")


if __name__ == "__main__":
    main()
