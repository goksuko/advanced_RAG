"""Tests for semantic vector indexing and retrieval."""

from pathlib import Path

import numpy as np
import pytest

import src.semantic as semantic
from src.searcher import search_chunks


def test_semantic_search_ranks_by_cosine_similarity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify semantic retrieval returns the closest chunk first."""
    chunks = [
        {"id": 0, "source": "a.txt", "text": "cats and dogs"},
        {"id": 1, "source": "b.txt", "text": "a sunny day"},
    ]
    progress_flags = []

    def encode(
        texts: list[str], show_progress_bar: bool = False
    ) -> np.ndarray:
        progress_flags.append(show_progress_bar)
        values = (
            [[1.0, 0.0], [0.0, 1.0]]
            if len(texts) == 2
            else [[0.9, 0.1]]
        )
        return np.asarray(values, dtype=np.float32)

    monkeypatch.setattr(semantic, "_encode", encode)
    index_path = tmp_path / "index.semantic.npz"
    semantic.write_vector_index(chunks, index_path)

    results = search_chunks(
        chunks,
        "pets",
        1,
        retrieval_method="semantic",
        vector_index_path=index_path,
    )

    assert results[0]["source"] == "a.txt"
    assert results[0]["score"] >= 0.9
    assert progress_flags == [True, False]


def test_incremental_vector_index_reuses_unchanged_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unchanged chunk vectors are preserved on incremental builds."""
    index_path = tmp_path / "index.semantic.npz"
    initial_chunks = [
        {"id": 0, "source": "same.txt", "text": "unchanged"},
        {"id": 1, "source": "changed.txt", "text": "old"},
    ]
    monkeypatch.setattr(
        semantic,
        "_encode",
        lambda texts, show_progress_bar=False: np.asarray(
            [[1.0, 0.0] for _ in texts], dtype=np.float32
        ),
    )
    semantic.write_vector_index(initial_chunks, index_path)
    calls: list[list[str]] = []

    def encode(
        texts: list[str], show_progress_bar: bool = False
    ) -> np.ndarray:
        calls.append(texts)
        return np.asarray([[0.0, 1.0] for _ in texts], dtype=np.float32)

    monkeypatch.setattr(semantic, "_encode", encode)
    semantic.write_vector_index(
        [
            {"id": 0, "source": "same.txt", "text": "unchanged"},
            {"id": 2, "source": "changed.txt", "text": "new"},
        ],
        index_path,
        previous_path=index_path,
        reuse_existing=True,
    )

    with np.load(index_path, allow_pickle=False) as saved:
        assert saved["chunk_ids"].tolist() == ["0", "2"]
        assert saved["embeddings"].tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert calls == [["new"]]
