"""Semantic vector index construction and retrieval."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_FORMAT_VERSION = 1


class SemanticIndexError(ValueError):
    """Represent an expected error while building or using a vector index."""


@lru_cache(maxsize=1)
def _load_model() -> Any:
    """Load the sentence-transformer model on CPU."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(MODEL_NAME, device="cpu")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise SemanticIndexError(
            f"Could not load embedding model {MODEL_NAME}: {error}"
        ) from error


def _encode(
    texts: list[str], show_progress_bar: bool = False
) -> np.ndarray:
    """Return normalized CPU embeddings for text values."""
    model = _load_model()
    embeddings: list[np.ndarray] = []
    progress = tqdm(
        total=len(texts),
        desc="Embedding chunks",
        unit="chunk",
        disable=not show_progress_bar,
    )
    try:
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            embeddings.append(
                model.encode(
                    batch,
                    batch_size=32,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            )
            progress.update(len(batch))
    except (OSError, RuntimeError, ValueError) as error:
        raise SemanticIndexError(
            f"Could not generate embeddings with {MODEL_NAME}: {error}"
        ) from error
    finally:
        progress.close()
    return np.asarray(np.concatenate(embeddings), dtype=np.float32)


def write_vector_index(
    chunks: list[dict[str, Any]],
    path: Path,
    previous_path: Path | None = None,
    reuse_existing: bool = False,
) -> None:
    """Write normalized chunk embeddings and their IDs to a sidecar file."""
    chunk_ids = [str(chunk["id"]) for chunk in chunks if "id" in chunk]
    if len(chunk_ids) != len(chunks):
        raise SemanticIndexError("Every indexed chunk must have an ID.")
    if len(set(chunk_ids)) != len(chunk_ids):
        raise SemanticIndexError("Chunk IDs must be unique.")

    reusable: dict[str, np.ndarray] = {}
    if (
        reuse_existing
        and previous_path is not None
        and previous_path.is_file()
    ):
        try:
            with np.load(previous_path, allow_pickle=False) as previous:
                if (
                    int(previous["format_version"]) == INDEX_FORMAT_VERSION
                    and str(previous["model"]) == MODEL_NAME
                    and bool(previous["normalized"])
                ):
                    previous_ids = previous["chunk_ids"].astype(str)
                    previous_embeddings = previous["embeddings"]
                    if len(previous_ids) == len(previous_embeddings):
                        reusable = {
                            chunk_id: embedding
                            for chunk_id, embedding in zip(
                                previous_ids, previous_embeddings
                            )
                        }
        except (OSError, KeyError, ValueError) as error:
            raise SemanticIndexError(
                f"Could not read existing vector index {previous_path}: "
                f"{error}"
            ) from error

    missing_chunks = [
        chunk for chunk, chunk_id in zip(chunks, chunk_ids)
        if chunk_id not in reusable
    ]
    new_embeddings = (
        _encode(
            [str(chunk["text"]) for chunk in missing_chunks],
            show_progress_bar=True,
        )
        if missing_chunks
        else np.empty((0, 0), dtype=np.float32)
    )
    if missing_chunks and (
        new_embeddings.ndim != 2
        or new_embeddings.shape[0] != len(missing_chunks)
    ):
        raise SemanticIndexError(
            "The embedding model returned invalid vectors."
        )

    new_by_id = {
        chunk_id: embedding
        for chunk_id, embedding in zip(
            (
                chunk_id for chunk_id in chunk_ids
                if chunk_id not in reusable
            ),
            new_embeddings,
        )
    }
    vectors = [
        reusable.get(chunk_id, new_by_id.get(chunk_id))
        for chunk_id in chunk_ids
    ]
    if vectors:
        dimensions = {vector.shape for vector in vectors if vector is not None}
        valid_vectors = [vector for vector in vectors if vector is not None]
        if len(dimensions) != 1 or len(valid_vectors) != len(vectors):
            raise SemanticIndexError(
                "Existing and newly generated embeddings have incompatible "
                "dimensions."
            )
        embeddings = np.stack(valid_vectors).astype(np.float32)
    else:
        embeddings = np.empty((0, 0), dtype=np.float32)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            np.savez_compressed(
                file,
                embeddings=embeddings,
                chunk_ids=np.asarray(chunk_ids, dtype=np.str_),
                model=np.asarray(MODEL_NAME),
                dimension=np.asarray(
                    embeddings.shape[1] if embeddings.ndim == 2 else 0
                ),
                normalized=np.asarray(True),
                format_version=np.asarray(INDEX_FORMAT_VERSION),
            )
    except OSError as error:
        raise SemanticIndexError(
            f"Could not write vector index {path}: {error}"
        ) from error


def search_vector_index(
    chunks: list[dict[str, Any]],
    query: str,
    k: int,
    path: Path,
) -> list[dict[str, Any]]:
    """Return the top-k chunks ranked by cosine similarity."""
    if not query.strip() or k == 0:
        return []
    try:
        with np.load(path, allow_pickle=False) as vector_index:
            if (
                int(vector_index["format_version"]) != INDEX_FORMAT_VERSION
                or str(vector_index["model"]) != MODEL_NAME
                or not bool(vector_index["normalized"])
            ):
                raise SemanticIndexError(
                    f"Vector index {path} has incompatible metadata."
                )
            vectors = vector_index["embeddings"]
            chunk_ids = vector_index["chunk_ids"].astype(str)
    except FileNotFoundError as error:
        raise SemanticIndexError(
            f"Semantic vector index not found: {path}. Run the index command."
        ) from error
    except (OSError, KeyError, ValueError) as error:
        if isinstance(error, SemanticIndexError):
            raise
        raise SemanticIndexError(
            f"Could not read vector index {path}: {error}"
        ) from error

    if not len(chunk_ids):
        return []
    if vectors.ndim != 2 or vectors.shape[0] != len(chunk_ids):
        raise SemanticIndexError(f"Vector index {path} is malformed.")

    query_vector = _encode([query])
    if query_vector.shape != (1, vectors.shape[1]):
        raise SemanticIndexError(
            "The query embedding dimension does not match the vector index."
        )
    chunk_by_id = {
        str(chunk["id"]): chunk for chunk in chunks if "id" in chunk
    }
    scores = vectors @ query_vector[0]
    scored = [
        {
            **chunk,
            "score": round(float(score), 6),
            "chunk_id": chunk.get("id"),
        }
        for chunk_id, score in zip(chunk_ids, scores)
        if (chunk := chunk_by_id.get(chunk_id)) is not None
    ]
    scored.sort(key=lambda result: (-result["score"], str(result["source"])))
    return scored[:k]
