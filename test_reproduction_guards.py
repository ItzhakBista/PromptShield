"""Protect original evidence and reject a corrupt cached source before loading."""
from pathlib import Path

import pytest

import reproduce_project
import source_dataset


def test_reproduction_refuses_original_repository():
    with pytest.raises(ValueError, match="OUTSIDE"):
        reproduce_project.reproduce(reproduce_project.ROOT)


def test_reproduction_does_not_overwrite_existing_directory(tmp_path):
    marker = tmp_path / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(FileExistsError, match="overwrite"):
        reproduce_project.reproduce(tmp_path)
    assert marker.read_text() == "keep"


def test_corrupt_source_is_rejected_without_network_or_replacement(tmp_path, monkeypatch):
    path = tmp_path / "train-00000-of-00001.parquet"
    path.write_bytes(b"corrupt input")

    def forbidden(*args, **kwargs):
        pytest.fail("An existing corrupt input must fail before any download")

    monkeypatch.setattr(source_dataset.urllib.request, "urlopen", forbidden)
    with pytest.raises(ValueError, match="checksum mismatch"):
        source_dataset.download_source(tmp_path)
    assert path.read_bytes() == b"corrupt input"
