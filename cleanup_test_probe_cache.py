"""Safely find and optionally remove old mutated-Test cache, never active data.

The earlier Test-independence verifier could leave a cache-*.arrow next to
`data/cleaned_dataset/test/data-00000-of-00001.arrow`. It has no effect on
active dataset loading, but it should not be committed to the project.

Default: read-only preview. `--remove` deletes ONLY cache files that:
  * are in the canonical cleaned Test folder,
  * have a `cache-*.arrow` filename,
  * are NOT referenced in that split's state.json, and
  * contain the verifier-specific probe marker.
Never delete the active data file or unrecognized caches.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
PROBE_MARKER = b"zzzzheldoutindependenceprobezzzz"


def locate_probe_caches(test_dir: Path) -> list[Path]:
    test_dir = Path(test_dir)
    state = json.loads((test_dir / "state.json").read_text(encoding="utf-8"))
    active = {
        Path(record["filename"]).name
        for record in state["_data_files"]
    }
    if not active or any(name.startswith("cache-") for name in active):
        raise ValueError("Unexpected active Test dataset references; refusing cleanup")
    matches: list[Path] = []
    for candidate in sorted(test_dir.glob("cache-*.arrow")):
        if not candidate.is_file() or candidate.name in active:
            continue
        # Verify marker in the actual contents, not just a filename match.
        with candidate.open("rb") as handle:
            if PROBE_MARKER not in handle.read():
                continue
        matches.append(candidate)
    return matches


def cleanup_probe_caches(test_dir: Path, *, remove: bool = False) -> list[Path]:
    candidates = locate_probe_caches(test_dir)
    if remove:
        for path in candidates:
            path.unlink()
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remove", action="store_true", help="Delete verified inactive probe caches")
    args = parser.parse_args()
    test_dir = PROJECT_ROOT / "data" / "cleaned_dataset" / "test"
    candidates = cleanup_probe_caches(test_dir, remove=args.remove)
    if not candidates:
        print("[PASS] No inactive Test-independence probe cache found")
        return
    for candidate in candidates:
        print(f"{'[REMOVED]' if args.remove else '[FOUND]'} {candidate}")
    if not args.remove:
        print("Preview only. To remove these verified caches, rerun with --remove")
    else:
        print(f"[PASS] Removed {len(candidates)} inactive probe cache file(s); active data untouched")


if __name__ == "__main__":
    main()
