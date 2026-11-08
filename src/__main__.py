"""Command-line interface for the advanced-rag project."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import fire
from tqdm import tqdm

_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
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


def _tokens(value: str) -> set[str]:
    return {token.lower() for token in _TOKEN_PATTERN.findall(value)}


def _positive_k(value: int) -> int:
    if value <= 0:
        raise CliError("k must be greater than zero.")
    elif value > 50:
        raise CliError("k must be less than or equal to 50.")
    return value


def _read_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError as error:
        raise CliError(f"File not found: {path}") from error
    except json.JSONDecodeError as error:
        raise CliError(f"Malformed JSON in {path}: {error.msg}.") from error
    except OSError as error:
        raise CliError(f"Could not read {path}: {error}") from error


def _write_json(path: Path, value: Any) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(value, file, indent=2, ensure_ascii=False)
            file.write("\n")
    except OSError as error:
        raise CliError(f"Could not write {path}: {error}") from error


def _load_index(index_path: Path) -> list[dict[str, Any]]:
    data = _read_json(index_path)
    if not isinstance(data, dict) or not isinstance(data.get("chunks"), list):
        raise CliError(f"Invalid index format in {index_path}.")
    return [
        chunk
        for chunk in data["chunks"]
        if isinstance(chunk, dict)
        and isinstance(chunk.get("text"), str)
        and isinstance(chunk.get("source"), str)
    ]


def _records(data: Any) -> list[dict[str, Any]]:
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


def _record_query(record: dict[str, Any]) -> str:
    for field in _QUERY_FIELDS:
        value = record.get(field)
        if isinstance(value, str):
            return value
    return ""


def _as_source_names(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        names: set[str] = set()
        for item in value:
            if isinstance(item, str):
                names.add(item)
            elif isinstance(item, dict):
                names.update(_as_source_names(
                    item.get("source", item.get("path", ""))))
        return names
    if isinstance(value, dict):
        return _as_source_names(value.get("source", value.get("path", "")))
    return set()


def _record_sources(record: dict[str, Any]) -> set[str]:
    sources: set[str] = set()
    for field in _SOURCE_FIELDS:
        if field in record:
            sources.update(_as_source_names(record[field]))
    return sources


def _record_id(record: dict[str, Any], position: int) -> str:
    for field in ("id", "question_id", "query_id"):
        value = record.get(field)
        if value is not None:
            return str(value)
    return str(position)


def _search_chunks(
    chunks: Iterable[dict[str, Any]], query: str, k: int
) -> list[dict[str, Any]]:
    if not query.strip() or k == 0:
        return []
    query_tokens = _tokens(query)
    if not query_tokens:
        return []

    scored: list[dict[str, Any]] = []
    for chunk in chunks:
        chunk_tokens = _tokens(str(chunk["text"]))
        overlap = query_tokens & chunk_tokens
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


def _resolve_index_path(index_path: str) -> Path:
    return Path(index_path)


def index(
    max_chunk_size: int = 10,
    raw_directory: str = "data/raw",
    processed_directory: str = "data/processed",
) -> None:
    """Ingest raw files and build a searchable JSON index."""
    if max_chunk_size <= 0:
        print(
            "Error: max_chunk_size must be greater than zero.",
            file=sys.stderr,
        )
        return
    elif max_chunk_size > 2000:
        print(
            "Error: max_chunk_size must be less than or equal to 2000.",
            file=sys.stderr,
        )
        return

    raw_path = Path(raw_directory)
    if not raw_path.is_dir():
        print(f"Error: raw directory not found: {raw_path}", file=sys.stderr)
        return

    files = sorted(path for path in raw_path.rglob("*") if path.is_file())
    chunks: list[dict[str, Any]] = []
    for file_path in tqdm(files, desc="Indexing files", unit="file"):
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            print(f"Warning: skipping {file_path}: {error}", file=sys.stderr)
            continue
        relative_source = file_path.relative_to(raw_path).as_posix()
        for start in range(0, len(text), max_chunk_size):
            chunk_text = text[start: start + max_chunk_size]
            if chunk_text.strip():
                chunks.append(
                    {
                        "id": len(chunks),
                        "source": relative_source,
                        "text": chunk_text,
                    }
                )

    output_path = Path(processed_directory) / "index.json"
    _write_json(output_path, {"version": 1, "chunks": chunks})
    print(
        f"Indexed {len(chunks)} chunks from {len(files)} files into "
        f"{output_path}."
    )


def search(
    query: str = "",
    k: int = 5,
    index_path: str = "data/processed/index.json",
) -> None:
    """Return the top-k indexed sources for one query."""
    if not isinstance(query, str) or not query.strip():
        print(json.dumps({"query": query, "results": []}, indent=2))
        return
    try:
        k = _positive_k(k)
        results = _search_chunks(_load_index(
            _resolve_index_path(index_path)), query, k)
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
) -> None:
    """Search every query in a dataset and save StudentSearchResults JSON."""
    try:
        k = _positive_k(k)
        chunks = _load_index(_resolve_index_path(index_path))
        records = _records(_read_json(Path(dataset_path)))
        results = []
        for position, record in enumerate(
            tqdm(records, desc="Searching dataset", unit="query")
        ):
            query = _record_query(record)
            hits = _search_chunks(chunks, query, k)
            results.append(
                {
                    "id": _record_id(record, position),
                    "query": query,
                    "sources": [hit["source"] for hit in hits],
                    "results": hits,
                }
            )
    except CliError as error:
        print(f"Error: {error}", file=sys.stderr)
        return

    output_path = Path(save_directory) / "StudentSearchResults.json"
    _write_json(output_path, {"results": results})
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
        k = _positive_k(k)
        hits = _search_chunks(_load_index(
            _resolve_index_path(index_path)), query, k)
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
        data = _read_json(Path(student_search_results_path))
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
    _write_json(output_path, {"results": output_results})
    print(f"Saved {len(output_results)} answers to {output_path}.")


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    """Report mean recall@k against sources in a ground-truth dataset."""
    try:
        result_data = _read_json(Path(student_search_results_path))
        if not isinstance(result_data, dict) or not isinstance(
            result_data.get("results"), list
        ):
            raise CliError(
                "StudentSearchResults JSON must contain a results array.")
        expected_records = _records(_read_json(Path(dataset_path)))
        expected_by_id = {
            _record_id(record, position): record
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
            gold = _record_sources(expected or {})
            retrieved = _as_source_names(item.get("sources", []))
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


def main() -> None:
    """Dispatch CLI commands through Python Fire."""
    if len(sys.argv) == 1:
        print(json.dumps({"results": []}))
        return
    fire.Fire(
        {
            "index": index,
            "search": search,
            "search_dataset": search_dataset,
            "answer": answer,
            "answer_dataset": answer_dataset,
            "evaluate": evaluate,
        }
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, TypeError, ValueError, fire.core.FireError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(2)
