"""Tests for persisted retrieval-result caching."""

import sys
from pathlib import Path
from types import ModuleType

import pytest

import src.__main__ as app
import src.query_cache as query_cache
import src.searcher as searcher
import src.semantic as semantic
from src.indexer import IndexResult
from src.query_cache import QueryResultCache


def test_query_result_cache_persists_and_evicts_least_recently_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cache entries persist across instances and stay bounded."""
    cache_path = tmp_path / "search-cache.sqlite3"
    cache = QueryResultCache(cache_path, max_entries=2)
    timestamps = iter((1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
    monkeypatch.setattr(query_cache.time, "time", lambda: next(timestamps))

    cache.put("first", [{"source": "first.py"}])
    cache.put("second", [{"source": "second.py"}])
    assert QueryResultCache(cache_path).get("first") == [
        {"source": "first.py"}
    ]
    cache.put("third", [{"source": "third.py"}])

    reopened = QueryResultCache(cache_path)
    assert reopened.get("first") == [{"source": "first.py"}]
    assert reopened.get("second") is None
    assert reopened.get("third") == [{"source": "third.py"}]


@pytest.mark.parametrize("incremental", [False, True])
def test_successful_indexing_clears_query_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    incremental: bool,
) -> None:
    """Verify full and incremental indexing renew the query cache."""
    processed_path = tmp_path / "processed"
    processed_path.mkdir()
    index_path = processed_path / "index.json"
    if incremental:
        index_path.write_text(
            '{"version":3,"max_chunk_size":800,"chunks":[],"file_hashes":{}}',
            encoding="utf-8",
        )
    cache = QueryResultCache(query_cache.query_cache_path(index_path))
    cache.put("stale-query", [{"source": "old.py"}])
    index_result = IndexResult([], {}, 0, 0, 0, [])
    monkeypatch.setattr(
        app, "index_directory", lambda *args, **kwargs: index_result
    )
    monkeypatch.setattr(
        app, "write_vector_index", lambda *args, **kwargs: None
    )

    app.index(
        raw_directory=str(tmp_path),
        processed_directory=str(processed_path),
        incremental=incremental,
    )

    assert index_path.is_file()
    assert cache.get("stale-query") is None


def test_search_result_cache_reuses_results_and_invalidates_on_index_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify retrieval results are cached per index generation."""
    index_path = tmp_path / "index.json"
    index_path.write_text("first index", encoding="utf-8")
    calls = 0

    def search_chunks(*args: object) -> list[dict[str, object]]:
        nonlocal calls
        calls += 1
        return [{"source": f"result-{calls}.py"}]

    monkeypatch.setattr(searcher, "search_chunks", search_chunks)
    chunks: list[dict[str, object]] = []
    first = searcher._search_chunks_cached(
        chunks, "query", 3, "bm25", index_path
    )
    second = searcher._search_chunks_cached(
        chunks, "query", 3, "bm25", index_path
    )

    index_path.write_text(
        "updated index with different size", encoding="utf-8"
    )
    updated = searcher._search_chunks_cached(
        chunks, "query", 3, "bm25", index_path
    )

    assert first == second == [{"source": "result-1.py"}]
    assert updated == [{"source": "result-2.py"}]
    assert calls == 2


def test_bm25_index_is_reused_for_same_chunk_text() -> None:
    """Verify in-process BM25 state is reused across queries."""
    searcher._bm25_index.cache_clear()
    chunks = [
        {"source": "adapter.py", "text": "load adapter weights"},
        {"source": "config.py", "text": "configuration options"},
    ]

    searcher._search_chunks_bm25(chunks, "adapter", 1)
    cache_misses = searcher._bm25_index.cache_info().misses
    searcher._search_chunks_bm25(chunks, "weights", 1)

    assert searcher._bm25_index.cache_info().misses == cache_misses
    assert searcher._bm25_index.cache_info().hits == 1


def test_embedding_model_is_loaded_once_per_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify semantic queries reuse the loaded embedding model."""
    calls: list[tuple[str, str]] = []

    class SentenceTransformerStub:
        def __init__(self, model_name: str, device: str) -> None:
            calls.append((model_name, device))

    module = ModuleType("sentence_transformers")
    setattr(module, "SentenceTransformer", SentenceTransformerStub)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    semantic._load_model.cache_clear()
    try:
        first = semantic._load_model()
        second = semantic._load_model()
    finally:
        semantic._load_model.cache_clear()

    assert first is second
    assert calls == [(semantic.MODEL_NAME, "cpu")]
