"""Tests for the local HTTP API query operations."""

import json
from pathlib import Path

import pytest

from src.api import ApiError, query_index


def _write_index(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "version": 3,
                "chunks": [
                    {
                        "id": 1,
                        "source": "adapter.py",
                        "text": "load adapter weights from a path",
                    },
                    {
                        "id": 2,
                        "source": "config.py",
                        "text": "configure the runtime",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


def test_query_index_returns_retrieval_results(tmp_path: Path) -> None:
    """Verify the query endpoint uses the configured local index."""
    index_path = tmp_path / "index.json"
    _write_index(index_path)

    response = query_index({"query": "adapter weights", "k": 1}, index_path)

    assert response["query"] == "adapter weights"
    assert response["results"][0]["source"] == "adapter.py"


def test_query_index_can_include_an_answer(tmp_path: Path) -> None:
    """Verify the answer endpoint returns context with its search results."""
    index_path = tmp_path / "index.json"
    _write_index(index_path)

    response = query_index(
        {"query": "adapter weights", "k": 1},
        index_path,
        include_answer=True,
    )

    assert response["answer"].startswith("Based on the retrieved context:")
    assert response["results"][0]["source"] == "adapter.py"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"query": 42}, "query must be a string"),
        ({"query": "adapter", "k": 0}, "k must be greater than zero"),
    ],
)
def test_query_index_rejects_invalid_requests(
    tmp_path: Path, payload: dict[str, object], message: str
) -> None:
    """Verify invalid request fields produce explicit API errors."""
    index_path = tmp_path / "index.json"
    _write_index(index_path)

    with pytest.raises(ApiError, match=message):
        query_index(payload, index_path)
