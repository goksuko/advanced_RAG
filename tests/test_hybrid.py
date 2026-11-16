"""Tests for hybrid lexical and semantic retrieval."""

from pathlib import Path

import pytest

import src.searcher as searcher
from src.searcher import CliError, search_chunks


def test_hybrid_search_fuses_full_rankings_with_rrf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify hybrid results combine both ranks and preserve chunk metadata."""
    chunks = [
        {
            "id": 1,
            "source": "a.py",
            "text": "adapter exact match",
            "symbol": "exact",
        },
        {
            "id": 2,
            "source": "b.py",
            "text": "adapter",
            "symbol": "semantic",
        },
        {
            "id": 3,
            "source": "c.py",
            "text": "adapter",
            "symbol": "lexical",
        },
    ]
    semantic_calls: list[int] = []

    def semantic_results(
        indexed_chunks: list[dict[str, object]],
        query: str,
        k: int,
        path: Path,
    ) -> list[dict[str, object]]:
        semantic_calls.append(k)
        assert query == "adapter exact"
        assert path == tmp_path / "index.semantic.npz"
        return [
            {"chunk_id": 2, "source": "b.py", "text": "adapter"},
            {"chunk_id": 3, "source": "c.py", "text": "adapter"},
            {"chunk_id": 1, "source": "a.py", "text": "adapter exact match"},
        ][:k]

    monkeypatch.setattr(searcher, "search_vector_index", semantic_results)
    lexical = [
        {"chunk_id": 1, "source": "a.py", "text": "adapter exact match"},
        {"chunk_id": 2, "source": "b.py", "text": "adapter"},
        {"chunk_id": 3, "source": "c.py", "text": "adapter"},
    ]
    monkeypatch.setattr(searcher, "_search_chunks_bm25", lambda *args: lexical)

    results = search_chunks(
        chunks,
        "adapter exact",
        2,
        retrieval_method="hybrid",
        vector_index_path=tmp_path / "index.semantic.npz",
    )

    assert [result["source"] for result in results] == ["b.py", "a.py"]
    assert results[0]["symbol"] == "semantic"
    assert results[0]["score"] == round(1 / 61 + 1 / 62, 6)
    assert results[1]["score"] == round(1 / 61 + 1 / 63, 6)
    assert semantic_calls == [len(chunks)]


def test_hybrid_search_requires_semantic_index_path() -> None:
    """Verify hybrid retrieval does not silently become lexical-only."""
    with pytest.raises(CliError, match="required for hybrid retrieval"):
        search_chunks(
            [{"source": "a.py", "text": "adapter"}],
            "adapter",
            1,
            retrieval_method="hybrid",
        )
