"""Lexical retrieval and dataset search operations."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from .query_cache import (
    QueryCacheError,
    QueryResultCache,
    query_cache_path,
)
from .semantic import SemanticIndexError, search_vector_index

_TOKEN_PATTERN = re.compile(r"[^\W\s]+", re.UNICODE)
_RRF_K = 60
_QUERY_CACHE_VERSION = 1
_QUERY_FIELDS = ("query", "question", "prompt", "input", "text")
_SOURCE_FIELDS = (
    "sources",
    "source",
    "relevant_sources",
    "gold_sources",
    "ground_truth",
    "documents",
    "contexts",
    "context",
)


class CliError(ValueError):
    """Represent an expected, user-facing CLI error."""


def _tokens(value: str) -> list[str]:
    return [
        token.lower()
        for token in _TOKEN_PATTERN.findall(value)
    ]


def positive_k(value: int) -> int:
    """Validate a requested result count."""
    if value <= 0:
        raise CliError("k must be greater than zero.")
    if value > 50:
        raise CliError("k must be less than or equal to 50.")
    return value


def read_json(path: Path) -> Any:
    """Read JSON and convert filesystem errors to CLI errors."""
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError as error:
        raise CliError(f"File not found: {path}") from error
    except json.JSONDecodeError as error:
        raise CliError(f"Malformed JSON in {path}: {error.msg}.") from error
    except OSError as error:
        raise CliError(f"Could not read {path}: {error}") from error


def write_json(path: Path, value: Any) -> None:
    """Write JSON and convert filesystem errors to CLI errors."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(value, file, indent=2, ensure_ascii=False)
            file.write("\n")
    except OSError as error:
        raise CliError(f"Could not write {path}: {error}") from error


def write_index_json(
    path: Path,
    metadata: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> None:
    """Write an index while reporting chunk serialization progress."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            serialized_metadata = json.dumps(
                metadata,
                indent=2,
                ensure_ascii=False,
            )
            file.write(serialized_metadata[:-1])
            file.write(',\n  "chunks": [')
            if chunks:
                file.write("\n")
                encoder = json.JSONEncoder(
                    indent=2,
                    ensure_ascii=False,
                )
                for position, chunk in enumerate(
                    tqdm(
                        chunks,
                        desc="Serializing and writing index",
                        unit="chunk",
                        total=len(chunks),
                    )
                ):
                    if position:
                        file.write(",\n")
                    serialized_chunk = encoder.encode(chunk)
                    file.write(
                        "    " + serialized_chunk.replace("\n", "\n    ")
                    )
                file.write("\n  ")
            file.write("]\n}\n")
    except OSError as error:
        raise CliError(f"Could not write {path}: {error}") from error


def load_index(index_path: Path) -> list[dict[str, Any]]:
    """Load valid searchable chunks from an index file."""
    data = read_json(index_path)
    if not isinstance(data, dict) or not isinstance(data.get("chunks"), list):
        raise CliError(f"Invalid index format in {index_path}.")
    return [
        chunk
        for chunk in data["chunks"]
        if isinstance(chunk, dict)
        and isinstance(chunk.get("text"), str)
        and isinstance(chunk.get("source"), str)
    ]


def records(data: Any) -> list[dict[str, Any]]:
    """Extract records from supported dataset JSON shapes."""
    if isinstance(data, list):
        values = data
    elif isinstance(data, dict):
        values = next(
            (
                data[key]
                for key in ("data", "items", "records", "questions")
                if isinstance(data.get(key), list)
            ),
            [data],
        )
    else:
        raise CliError("Dataset JSON must contain an object or an array.")

    return [record for record in values if isinstance(record, dict)]


def record_query(record: dict[str, Any]) -> str:
    """Extract a query string from a dataset record."""
    for field in _QUERY_FIELDS:
        value = record.get(field)
        if isinstance(value, str):
            return value
    return ""


def as_source_names(value: Any) -> set[str]:
    """Normalize source references from supported dataset structures."""
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        names: set[str] = set()
        for item in value:
            if isinstance(item, str):
                names.add(item)
            elif isinstance(item, dict):
                names.update(as_source_names(
                    item.get("source", item.get("path", ""))))
        return names
    if isinstance(value, dict):
        return as_source_names(value.get("source", value.get("path", "")))
    return set()


def record_sources(record: dict[str, Any]) -> set[str]:
    """Extract normalized ground-truth sources from a dataset record."""
    sources: set[str] = set()
    for field in _SOURCE_FIELDS:
        if field in record:
            sources.update(as_source_names(record[field]))
    return sources


def record_id(record: dict[str, Any], position: int) -> str:
    """Return a stable dataset record identifier."""
    for field in ("id", "question_id", "query_id"):
        value = record.get(field)
        if value is not None:
            return str(value)
    return str(position)


def _search_chunks_token_overlap(
    chunks: Iterable[dict[str, Any]], query: str, k: int
) -> list[dict[str, Any]]:
    if not query.strip() or k == 0:
        return []
    query_tokens = set(_tokens(query))
    if not query_tokens:
        return []

    scored: list[dict[str, Any]] = []
    for chunk in chunks:
        chunk_tokens = set(_tokens(str(chunk["text"])))
        overlap = query_tokens.intersection(chunk_tokens)
        if not overlap:
            continue
        score = len(overlap) / len(query_tokens)
        scored.append(
            {
                "source": chunk["source"],
                "text": chunk["text"],
                "score": round(score, 6),
                "chunk_id": chunk.get("id"),
            }
        )
    scored.sort(key=lambda result: (-result["score"], result["source"]))
    return scored[:k]


def _search_chunks_bm25(
    chunks: list[dict[str, Any]], query: str, k: int
) -> list[dict[str, Any]]:
    """Return BM25-ranked chunks for a query."""
    if not query.strip() or k == 0:
        return []
    query_tokens = _tokens(query)
    if not query_tokens:
        return []

    texts = tuple(str(chunk["text"]) for chunk in chunks)
    if not texts:
        return []
    bm25, chunk_token_sets = _bm25_index(texts)
    scores = bm25.get_scores(query_tokens)
    scored = [
        {
            "source": chunk["source"],
            "text": chunk["text"],
            "score": round(float(score), 6),
            "chunk_id": chunk.get("id"),
        }
        for position, (chunk, score) in enumerate(zip(chunks, scores))
        if set(query_tokens).intersection(chunk_token_sets[position])
    ]
    scored.sort(key=lambda result: (-result["score"], result["source"]))
    return scored[:k]


@lru_cache(maxsize=2)
def _bm25_index(
    texts: tuple[str, ...],
) -> tuple[BM25Okapi, tuple[frozenset[str], ...]]:
    """Build and retain BM25 state for recently used chunk collections."""
    tokenized_chunks = [_tokens(text) for text in texts]
    bm25 = BM25Okapi(
        tqdm(
            tokenized_chunks,
            desc="Building BM25 index",
            unit="chunk",
            leave=False,
        )
    )
    return bm25, tuple(frozenset(tokens) for tokens in tokenized_chunks)


def _hybrid_chunk_key(chunk: dict[str, Any]) -> tuple[str, ...]:
    chunk_id = chunk.get("chunk_id")
    if chunk_id is not None:
        return ("id", str(chunk_id))
    return (
        "content",
        str(chunk.get("source", "")),
        str(chunk.get("text", "")),
    )


def _search_chunks_hybrid(
    chunks: list[dict[str, Any]],
    query: str,
    k: int,
    vector_index_path: Path,
) -> list[dict[str, Any]]:
    """Fuse complete BM25 and semantic rankings using reciprocal rank."""
    if not query.strip() or k == 0:
        return []

    lexical_results = _search_chunks_bm25(chunks, query, len(chunks))
    try:
        semantic_results = search_vector_index(
            chunks, query, len(chunks), vector_index_path
        )
    except SemanticIndexError as error:
        raise CliError(str(error)) from error

    chunk_by_key = {
        _hybrid_chunk_key({**chunk, "chunk_id": chunk.get("id")}): chunk
        for chunk in chunks
    }
    fused_scores: dict[tuple[str, ...], float] = {}
    for results in (lexical_results, semantic_results):
        for rank, result in enumerate(results, start=1):
            key = _hybrid_chunk_key(result)
            fused_scores[key] = fused_scores.get(key, 0.0) + (
                1.0 / (_RRF_K + rank)
            )

    fused = [
        {
            **chunk_by_key[key],
            "score": round(score, 6),
            "chunk_id": chunk_by_key[key].get("id"),
        }
        for key, score in fused_scores.items()
        if key in chunk_by_key
    ]
    fused.sort(
        key=lambda result: (
            -result["score"],
            str(result["source"]),
            str(result.get("chunk_id", "")),
        )
    )
    return fused[:k]


def search_chunks(
    chunks: list[dict[str, Any]],
    query: str,
    k: int,
    retrieval_method: str = "bm25",
    vector_index_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Search chunks using the selected retrieval method."""
    if retrieval_method == "bm25":
        return _search_chunks_bm25(chunks, query, k)
    if retrieval_method == "token_overlap":
        return _search_chunks_token_overlap(chunks, query, k)
    if retrieval_method == "semantic":
        if vector_index_path is None:
            raise CliError(
                "A vector index path is required for semantic retrieval."
            )
        try:
            return search_vector_index(
                chunks, query, k, vector_index_path
            )
        except SemanticIndexError as error:
            raise CliError(str(error)) from error
    if retrieval_method == "hybrid":
        if vector_index_path is None:
            raise CliError(
                "A vector index path is required for hybrid retrieval."
            )
        return _search_chunks_hybrid(
            chunks, query, k, vector_index_path
        )
    raise CliError(
        "retrieval_method must be 'bm25', 'semantic', 'hybrid', or "
        "'token_overlap'."
    )


def _vector_index_path(index_path: Path) -> Path:
    return index_path.with_name(f"{index_path.stem}.semantic.npz")


def _query_cache_path(index_path: Path) -> Path:
    return query_cache_path(index_path)


def _file_generation(path: Path) -> tuple[str, int, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise CliError(
            f"Could not inspect index file {path}: {error}"
        ) from error
    return (
        str(path.resolve()),
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def _cache_key(
    query: str,
    k: int,
    retrieval_method: str,
    index_path: Path,
    vector_index_path: Path,
) -> str:
    generation = [
        _QUERY_CACHE_VERSION,
        _file_generation(index_path),
    ]
    if retrieval_method in ("semantic", "hybrid"):
        generation.append(_file_generation(vector_index_path))
    cache_data = json.dumps(
        [generation, retrieval_method, query, k],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(cache_data.encode("utf-8")).hexdigest()


def _search_chunks_cached(
    chunks: list[dict[str, Any]],
    query: str,
    k: int,
    retrieval_method: str,
    index_path: Path,
) -> list[dict[str, Any]]:
    """Search with a persistent cache keyed to the current index files."""
    vector_path = _vector_index_path(index_path)
    cache = QueryResultCache(_query_cache_path(index_path))
    try:
        key = _cache_key(
            query, k, retrieval_method, index_path, vector_path
        )
        cached_results = cache.get(key)
        if cached_results is not None:
            logging.getLogger(__name__).debug(
                "Query cache hit for retrieval method %s.",
                retrieval_method,
            )
            return cached_results
        logging.getLogger(__name__).debug(
            "Query cache miss for retrieval method %s.",
            retrieval_method,
        )
        results = search_chunks(
            chunks, query, k, retrieval_method, vector_path
        )
        cache.put(key, results)
        return results
    except QueryCacheError as error:
        raise CliError(str(error)) from error


def search(
    query: str = "",
    k: int = 5,
    index_path: str = "data/processed/index.json",
    retrieval_method: str = "bm25",
) -> None:
    """Return the top-k indexed sources for one query."""
    if not isinstance(query, str) or not query.strip():
        print(json.dumps({"query": query, "results": []}, indent=2))
        return
    try:
        k = positive_k(k)
        index_file = Path(index_path)
        results = _search_chunks_cached(
            load_index(index_file),
            query,
            k,
            retrieval_method,
            index_file,
        )
    except CliError as error:
        print(f"Error: {error}", file=sys.stderr)
        return
    print(json.dumps({"query": query, "results": results},
          indent=2, ensure_ascii=False))


def search_dataset(
    dataset_path: str,
    k: int = 5,
    save_directory: str = "data/processed",
    index_path: str = "data/processed/index.json",
    retrieval_method: str = "bm25",
) -> None:
    """Search every query in a dataset and save its results."""
    try:
        k = positive_k(k)
        index_file = Path(index_path)
        chunks = load_index(index_file)
        dataset_records = records(read_json(Path(dataset_path)))
        results = []
        for position, record in enumerate(
            tqdm(dataset_records, desc="Searching dataset", unit="query")
        ):
            query = record_query(record)
            hits = _search_chunks_cached(
                chunks,
                query,
                k,
                retrieval_method,
                index_file,
            )
            results.append(
                {
                    "id": record_id(record, position),
                    "query": query,
                    "sources": [hit["source"] for hit in hits],
                    "results": hits,
                }
            )
    except CliError as error:
        print(f"Error: {error}", file=sys.stderr)
        return

    output_path = Path(save_directory) / "StudentSearchResults.json"
    write_json(output_path, {"results": results})
    print(f"Saved {len(results)} search results to {output_path}.")


def _answer_from_hits(query: str, hits: list[dict[str, Any]]) -> str:
    if not query.strip():
        return "No answer could be generated because the query is empty."
    if not hits:
        return "No relevant context was found."
    context = " ".join(str(hit["text"]).strip() for hit in hits)
    return f"Based on the retrieved context: {context}"


def answer(
    query: str = "",
    k: int = 5,
    index_path: str = "data/processed/index.json",
    retrieval_method: str = "bm25",
) -> None:
    """Answer one query using the retrieved indexed context."""
    if not isinstance(query, str) or not query.strip():
        print(
            json.dumps(
                {
                    "query": query,
                    "answer": (
                        "No answer could be generated because "
                        "the query is empty."
                    ),
                    "results": [],
                },
                indent=2,
            )
        )
        return
    try:
        k = positive_k(k)
        index_file = Path(index_path)
        hits = _search_chunks_cached(
            load_index(index_file),
            query,
            k,
            retrieval_method,
            index_file,
        )
    except CliError as error:
        print(f"Error: {error}", file=sys.stderr)
        return
    print(
        json.dumps(
            {"query": query, "answer": _answer_from_hits(
                query, hits), "results": hits},
            indent=2,
            ensure_ascii=False,
        )
    )


def answer_dataset(
    student_search_results_path: str,
    save_directory: str = "data/processed",
) -> None:
    """Generate answers for StudentSearchResults JSON."""
    try:
        data = read_json(Path(student_search_results_path))
        if not isinstance(data, dict) or not isinstance(
                data.get("results"), list):
            raise CliError(
                "StudentSearchResults JSON must contain a results array.")
        output_results = []
        for item in tqdm(
                data["results"], desc="Answering dataset", unit="query"):
            if not isinstance(item, dict):
                continue
            query = str(item.get("query", ""))
            hits = item.get("results", [])
            if not isinstance(hits, list):
                hits = []
            output_results.append(
                {**item, "answer": _answer_from_hits(query, hits)})
    except CliError as error:
        print(f"Error: {error}", file=sys.stderr)
        return

    output_path = Path(save_directory) / "StudentSearchResultsAndAnswer.json"
    write_json(output_path, {"results": output_results})
    print(f"Saved {len(output_results)} answers to {output_path}.")


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    """Report mean recall@k against sources in a ground-truth dataset."""
    try:
        result_data = read_json(Path(student_search_results_path))
        if not isinstance(result_data, dict) or not isinstance(
            result_data.get("results"), list
        ):
            raise CliError(
                "StudentSearchResults JSON must contain a results array.")
        expected_records = records(read_json(Path(dataset_path)))
        expected_by_id = {
            record_id(record, position): record
            for position, record in enumerate(expected_records)
        }
        recalls: list[float] = []
        for position, item in enumerate(
            tqdm(result_data["results"],
                 desc="Evaluating results", unit="query")
        ):
            if not isinstance(item, dict):
                continue
            expected = expected_by_id.get(str(item.get("id", position)))
            if expected is None and position < len(expected_records):
                expected = expected_records[position]
            gold = record_sources(expected or {})
            retrieved = as_source_names(item.get("sources", []))
            if gold:
                recalls.append(len(gold & retrieved) / len(gold))
        recall = sum(recalls) / len(recalls) if recalls else 0.0
    except CliError as error:
        print(f"Error: {error}", file=sys.stderr)
        return

    print(
        json.dumps(
            {
                "metric": "recall@k",
                "recall": round(recall, 6),
                "evaluated_queries": len(recalls),
            },
            indent=2,
        )
    )
