"""Tests for source-aware indexing."""


from pathlib import Path

import pytest

import src.indexer as indexer
from src.indexer import chunk_text, index_directory


def test_python_chunking_preserves_module_and_symbol_metadata() -> None:
    """Verify Python chunks retain module and symbol metadata."""
    chunks = chunk_text(
        "import os\n\nclass Runner:\n"
        "    def run(self):\n        return os.name\n",
        ".py",
        200,
    )

    assert [chunk["symbol"] for chunk in chunks] == ["module", "Runner"]
    assert all(chunk["language"] == "python" for chunk in chunks)


def test_markdown_chunking_splits_by_headings() -> None:
    """Verify Markdown chunks are split at heading boundaries."""
    chunks = chunk_text(
        "# Introduction\n\nOverview.\n\n## API\n\n`load_lora_adapter`\n",
        ".md",
        200,
    )

    assert [chunk["heading"] for chunk in chunks] == [
        "Introduction",
        "API",
    ]
    assert all(chunk["language"] == "markdown" for chunk in chunks)


def test_chunk_size_is_respected() -> None:
    """Verify fallback chunks do not exceed the configured size."""
    chunks = chunk_text("paragraph " * 20, ".txt", 25)

    assert chunks
    assert all(len(str(chunk["text"])) <= 25 for chunk in chunks)


def test_incremental_index_only_rechunks_changed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unchanged chunks are reused and deleted files are removed."""
    unchanged_file = tmp_path / "unchanged.txt"
    changed_file = tmp_path / "changed.txt"
    deleted_file = tmp_path / "deleted.txt"
    unchanged_file.write_text("unchanged source", encoding="utf-8")
    changed_file.write_text("old source", encoding="utf-8")
    deleted_file.write_text("deleted source", encoding="utf-8")

    original = indexer.chunk_text
    initial = index_directory(tmp_path, 200)
    unchanged_chunks = [
        chunk for chunk in initial.chunks
        if chunk["source"] == "unchanged.txt"
    ]
    changed_file.write_text("updated source", encoding="utf-8")
    deleted_file.unlink()

    chunked_texts = []

    def track_chunk_text(
        text: str, suffix: str, max_chunk_size: int
    ) -> list[dict[str, object]]:
        chunked_texts.append(text)
        return original(text, suffix, max_chunk_size)

    monkeypatch.setattr(indexer, "chunk_text", track_chunk_text)
    discovered_counts: list[int] = []
    updated = index_directory(
        tmp_path,
        200,
        on_files_discovered=discovered_counts.append,
        previous_chunks=initial.chunks,
        previous_file_hashes=initial.file_hashes,
        incremental=True,
    )

    assert discovered_counts == [2]
    assert chunked_texts == ["updated source"]
    assert updated.reindexed_file_count == 1
    assert updated.removed_file_count == 1
    assert [
        chunk for chunk in updated.chunks
        if chunk["source"] == "unchanged.txt"
    ] == unchanged_chunks
    assert "deleted.txt" not in updated.file_hashes
    assert all(
        chunk["source"] != "deleted.txt"
        for chunk in updated.chunks
    )
