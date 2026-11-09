"""Command-line interface for the advanced-rag project."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import fire
from tqdm import tqdm

from advanced_rag.indexer import index_directory
from advanced_rag.searcher import (
    answer,
    answer_dataset,
    evaluate,
    search,
    search_dataset,
    write_json,
)


def index(
    max_chunk_size: int = 800,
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

    start_time = time.perf_counter()
    raw_path = Path(raw_directory)
    progress = tqdm(desc="Indexing files", unit="file")
    try:
        chunks, file_count, skipped = index_directory(
            raw_path,
            max_chunk_size,
            on_file=lambda _: progress.update(1),
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return
    finally:
        progress.close()

    for warning in skipped:
        print(f"Warning: skipping {warning}", file=sys.stderr)

    output_path = Path(processed_directory) / "index.json"
    write_json(output_path, {"version": 1, "chunks": chunks})
    print(
        f"Indexed {len(chunks)} chunks from {file_count} files into "
        f"{output_path}."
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
