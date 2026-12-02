"""Persistent, bounded storage for retrieval results."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

MAX_CACHE_ENTRIES = 500


def query_cache_path(index_path: Path) -> Path:
    """Return the cache database path associated with an index file."""
    return index_path.with_name(
        f"{index_path.stem}.query-cache.sqlite3"
    )


class QueryCacheError(ValueError):
    """Represent an expected error while reading or writing query cache."""


class QueryResultCache:
    """Store JSON-serializable search results in a bounded SQLite cache."""

    def __init__(
        self, path: Path, max_entries: int = MAX_CACHE_ENTRIES
    ) -> None:
        """Initialize a cache at path with a bounded number of entries."""
        if max_entries <= 0:
            raise QueryCacheError("max_entries must be greater than zero.")
        self.path = path
        self.max_entries = max_entries

    def get(self, key: str) -> list[dict[str, Any]] | None:
        """Return a cached result and refresh its least-recently-used time."""
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            row = connection.execute(
                "SELECT results FROM query_results WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            connection.execute(
                "UPDATE query_results SET last_used = ? "
                "WHERE cache_key = ?",
                (time.time(), key),
            )
            connection.commit()
        except (OSError, sqlite3.Error) as error:
            raise QueryCacheError(
                f"Could not read query cache {self.path}: {error}"
            ) from error
        finally:
            if connection is not None:
                connection.close()

        try:
            results = json.loads(row[0])
        except json.JSONDecodeError as error:
            raise QueryCacheError(
                f"Invalid cached results in {self.path}: {error}"
            ) from error
        if not isinstance(results, list) or not all(
            isinstance(result, dict) for result in results
        ):
            raise QueryCacheError(
                f"Invalid cached results in {self.path}."
            )
        return results

    def put(self, key: str, results: list[dict[str, Any]]) -> None:
        """Persist results and evict least-recently-used entries as needed."""
        try:
            serialized_results = json.dumps(
                results, ensure_ascii=False, separators=(",", ":")
            )
        except (TypeError, ValueError) as error:
            raise QueryCacheError(
                f"Could not serialize results for query cache: {error}"
            ) from error

        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            connection.execute(
                """
                INSERT INTO query_results (cache_key, results, last_used)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    results = excluded.results,
                    last_used = excluded.last_used
                """,
                (key, serialized_results, time.time()),
            )
            connection.execute(
                """
                DELETE FROM query_results
                WHERE cache_key IN (
                    SELECT cache_key FROM query_results
                    ORDER BY last_used DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (self.max_entries,),
            )
            connection.commit()
        except (OSError, sqlite3.Error) as error:
            raise QueryCacheError(
                f"Could not write query cache {self.path}: {error}"
            ) from error
        finally:
            if connection is not None:
                connection.close()

    def clear(self) -> None:
        """Remove all cached query results without deleting the cache file."""
        if not self.path.exists():
            return
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            connection.execute("DELETE FROM query_results")
            connection.commit()
        except (OSError, sqlite3.Error) as error:
            raise QueryCacheError(
                f"Could not clear query cache {self.path}: {error}"
            ) from error
        finally:
            if connection is not None:
                connection.close()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS query_results (
                    cache_key TEXT PRIMARY KEY,
                    results TEXT NOT NULL,
                    last_used REAL NOT NULL
                )
                """
            )
        except sqlite3.Error:
            connection.close()
            raise
        return connection
