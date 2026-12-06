"""Command-line interface for the advanced-rag project."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import fire
from tqdm import tqdm

from .api import serve as serve_api
from .indexer import index_directory
from .query_cache import (
    QueryCacheError,
    QueryResultCache,
    query_cache_path,
)
from .searcher import (
    CliError,
    answer,
    answer_dataset,
    evaluate,
    read_json,
    search,
    search_dataset,
    write_index_json,
)
from .semantic import SemanticIndexError, write_vector_index


def index(
    max_chunk_size: int = 800,
    raw_directory: str = "data/raw",
    processed_directory: str = "data/processed",
    incremental: bool = False,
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

    start_time = time.perf_counter()
    raw_path = Path(raw_directory)
    output_path = Path(processed_directory) / "index.json"
    vector_index_path = output_path.with_name(
        f"{output_path.stem}.semantic.npz"
    )
    previous_chunks = None
    previous_file_hashes = None
    incremental_ready = False
    if incremental and output_path.is_file():
        try:
            previous_index = read_json(output_path)
        except CliError as error:
            print(f"Error: {error}", file=sys.stderr)
            return
        if isinstance(previous_index, dict):
            candidate_chunks = previous_index.get("chunks")
            candidate_file_hashes = previous_index.get("file_hashes")
            if (
                previous_index.get("version") == 3
                and previous_index.get("max_chunk_size") == max_chunk_size
                and isinstance(candidate_chunks, list)
                and all(isinstance(chunk, dict) for chunk in candidate_chunks)
                and isinstance(candidate_file_hashes, dict)
                and all(
                    isinstance(source, str) and isinstance(file_hash, str)
                    for source, file_hash in candidate_file_hashes.items()
                )
            ):
                previous_chunks = candidate_chunks
                previous_file_hashes = candidate_file_hashes
                incremental_ready = True
        if not incremental_ready:
            print(
                "Existing index has no compatible file manifest; "
                "performing a full rebuild.",
                file=sys.stderr,
            )
    elif incremental:
        print(
            "No existing index found; performing a full build.",
            file=sys.stderr,
        )

    progress = tqdm(
        desc="Checking files" if incremental else "Indexing files",
        unit="file",
    )
    try:
        result = index_directory(
            raw_path,
            max_chunk_size,
            on_file=lambda _: progress.update(1),
            on_files_discovered=lambda total: progress.reset(total=total),
            previous_chunks=previous_chunks,
            previous_file_hashes=previous_file_hashes,
            incremental=incremental_ready,
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return
    finally:
        progress.close()

    for warning in result.skipped:
        print(f"Warning: skipping {warning}", file=sys.stderr)

    try:
        write_vector_index(
            result.chunks,
            vector_index_path,
            previous_path=vector_index_path,
            reuse_existing=incremental_ready,
        )
        write_index_json(
            output_path,
            {
                "version": 3,
                "max_chunk_size": max_chunk_size,
                "file_hashes": result.file_hashes,
            },
            result.chunks,
        )
    except (CliError, SemanticIndexError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return
    try:
        QueryResultCache(query_cache_path(output_path)).clear()
    except QueryCacheError as error:
        print(
            f"Warning: index updated, but could not clear the query cache: "
            f"{error}",
            file=sys.stderr,
        )
    if incremental:
        print(
            f"Indexed {len(result.chunks)} chunks from {result.file_count} "
            f"files; re-indexed {result.reindexed_file_count} files and "
            f"removed {result.removed_file_count} deleted files into "
            f"{output_path} with semantic vectors at {vector_index_path}."
        )
    else:
        print(
            f"Indexed {len(result.chunks)} chunks from "
            f"{result.file_count} files into {output_path} with semantic "
            f"vectors at {vector_index_path}."
        )
    print(f"Total time: {time.perf_counter() - start_time:.2f} seconds")


def main() -> None:
    """Dispatch CLI commands through Python Fire."""
    if len(sys.argv) == 1:
        print(json.dumps({"results": []}))
        return
    fire.Fire(
        {
            "index": index,
            "serve": serve_api,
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
