"""Tests for the advanced-rag package entry point."""

from advanced_rag import main
from advanced_rag.searcher import search_chunks


def test_main(capsys) -> None:
    """Verify that the application entry point prints its greeting."""
    main()

    captured = capsys.readouterr()

    assert captured.out == "Hello from advanced-rag!\n"


def test_bm25_retrieval_prioritizes_relevant_terms() -> None:
    """Verify BM25 returns the most relevant matching chunk first."""
    chunks = [
        {"source": "unrelated.py", "text": "class Runner: pass"},
        {"source": "config.py", "text": "class Config: pass"},
        {
            "source": "adapter.py",
            "text": "def load_lora_adapter(adapter_path): pass",
        },
    ]

    results = search_chunks(
        chunks,
        "load_lora_adapter",
        1,
    )

    assert len(results) == 1
    assert results[0]["source"] == "adapter.py"
    assert results[0]["score"] > 0


def test_token_overlap_remains_available_as_baseline() -> None:
    """Verify the original lexical baseline can still be selected."""
    chunks = [
        {"source": "runner.py", "text": "class Runner: pass"},
    ]

    results = search_chunks(
        chunks,
        "Runner",
        1,
        retrieval_method="token_overlap",
    )

    assert results[0]["source"] == "runner.py"
