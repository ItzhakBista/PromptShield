"""Safe cross-platform resolution of paths in frozen PromptShield manifests.

Original manifest strings (including Windows backslashes) remain unchanged.
Only a project-local artifacts/models/*.joblib file can be opened. Loading
still requires separate SHA-256 verification by its caller.
"""
from __future__ import annotations

from pathlib import Path


def trusted_model_file(root: Path, stored_path: str) -> Path:
    """Resolve legacy Windows / new POSIX relative model paths without traversal."""
    if not isinstance(stored_path, str) or not stored_path:
        raise ValueError("Missing frozen pipeline path")

    portable = stored_path.replace("\\", "/")
    parts = portable.split("/")
    if (
        len(parts) != 3
        or parts[0:2] != ["artifacts", "models"]
        or any(p in ("", ".", "..") or ":" in p or "\x00" in p for p in parts)
        or not parts[-1].endswith(".joblib")
    ):
        raise ValueError(f"Invalid pipeline location: {stored_path!r}")

    root = Path(root).resolve()
    allowed = (root / "artifacts" / "models").resolve()
    if not allowed.is_relative_to(root):
        raise ValueError("Trusted model directory must be inside the project root")
    result = (allowed / parts[-1]).resolve()
    if result.parent != allowed or result.suffix != ".joblib":
        raise ValueError(f"Pipeline path is outside the trusted directory: {stored_path!r}")
    return result
