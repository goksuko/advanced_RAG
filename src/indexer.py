"""Source-aware document chunking and index construction."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import tree_sitter_python
from markdown_it import MarkdownIt
from tree_sitter import Language, Node, Parser

_MARKDOWN_SUFFIXES = {".md", ".markdown", ".mdown", ".mkdn"}
_PYTHON_SUFFIXES = {".py", ".pyi"}
_TEXT_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".json",
    ".rst",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
_SKIPPED_DIRECTORIES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
    "dist",
}


@dataclass(frozen=True)
class _Segment:
    text: str
    start: int
    end: int
    symbol: str | None = None
    heading: str | None = None


@dataclass(frozen=True)
class IndexResult:
    """Hold chunks and per-file state produced by an indexing pass."""

    chunks: list[dict[str, object]]
    file_hashes: dict[str, str]
    file_count: int
    reindexed_file_count: int
    removed_file_count: int
    skipped: list[str]


def _line_start_offsets(text: str) -> list[int]:
    offsets = [0]
    offsets.extend(match.end() for match in re.finditer("\n", text))
    return offsets


def _line_number(text: str, character_index: int) -> int:
    return text.count("\n", 0, character_index) + 1


def _split_by_size(
    segment: _Segment, max_chunk_size: int
) -> list[_Segment]:
    if len(segment.text) <= max_chunk_size:
        return [segment]

    chunks = []
    for start in range(0, len(segment.text), max_chunk_size):
        end = min(start + max_chunk_size, len(segment.text))
        chunks.append(
            _Segment(
                text=segment.text[start:end],
                start=segment.start + start,
                end=segment.start + end,
                symbol=segment.symbol,
                heading=segment.heading,
            )
        )
    return chunks


def _python_symbol(node: Node, source: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return source[name_node.start_byte:name_node.end_byte].decode(
            "utf-8", errors="replace"
        )
    for child in node.children:
        if child.type in {"class_definition", "function_definition"}:
            return _python_symbol(child, source)
    return "module"


def _python_segments(text: str) -> list[_Segment]:
    source = text.encode("utf-8")
    parser = Parser(Language(tree_sitter_python.language()))
    tree = parser.parse(source)
    nodes = [
        node for node in tree.root_node.children
        if node.type in {
            "class_definition",
            "function_definition",
            "decorated_definition",
        }
    ]
    if not nodes:
        return [_Segment(text=text, start=0, end=len(text))]

    segments: list[_Segment] = []
    cursor = 0
    for node in nodes:
        start = len(source[:node.start_byte].decode(
            "utf-8", errors="replace"
        ))
        end = len(source[:node.end_byte].decode(
            "utf-8", errors="replace"
        ))
        if text[cursor:start].strip():
            segments.append(_Segment(
                text=text[cursor:start],
                start=cursor,
                end=start,
                symbol="module",
            ))
        segments.append(_Segment(
            text=text[start:end],
            start=start,
            end=end,
            symbol=_python_symbol(node, source),
        ))
        cursor = end
    if text[cursor:].strip():
        segments.append(_Segment(
            text=text[cursor:],
            start=cursor,
            end=len(text),
            symbol="module",
        ))
    return segments


def _markdown_segments(text: str) -> list[_Segment]:
    tokens = MarkdownIt().parse(text)
    if not tokens:
        return []

    heading_starts: list[tuple[int, str]] = []
    for index, token in enumerate(tokens):
        if token.type != "heading_open" or token.map is None:
            continue
        heading = ""
        if index + 1 < len(tokens) and tokens[index + 1].type == "inline":
            heading = tokens[index + 1].content
        heading_starts.append((token.map[0], heading))

    if not heading_starts:
        segments = []
        line_offsets = _line_start_offsets(text)
        for token in tokens:
            if token.type not in {
                "paragraph_open",
                "fence",
                "code_block",
            } or token.map is None:
                continue
            start = line_offsets[token.map[0]]
            end = (
                line_offsets[token.map[1]]
                if token.map[1] < len(line_offsets)
                else len(text)
            )
            segments.append(
                _Segment(text=text[start:end], start=start, end=end)
            )
        return segments or [_Segment(text=text, start=0, end=len(text))]

    segments = []
    line_offsets = _line_start_offsets(text)
    first_start = line_offsets[heading_starts[0][0]]
    if first_start > 0 and text[:first_start].strip():
        segments.append(_Segment(
            text=text[:first_start],
            start=0,
            end=first_start,
        ))
    for index, (start_line, heading) in enumerate(heading_starts):
        end_line = (
            heading_starts[index + 1][0]
            if index + 1 < len(heading_starts)
            else len(line_offsets)
        )
        start = line_offsets[start_line]
        end = (
            line_offsets[end_line]
            if end_line < len(line_offsets)
            else len(text)
        )
        section = text[start:end]
        if section.strip():
            segments.append(_Segment(
                text=section,
                start=start,
                end=end,
                heading=heading,
            ))
    return segments


def _generic_segments(text: str) -> list[_Segment]:
    segments = []
    cursor = 0
    for match in re.finditer(r"\n\s*\n+", text):
        end = match.start()
        if text[cursor:end].strip():
            segments.append(_Segment(
                text=text[cursor:end],
                start=cursor,
                end=end,
            ))
        cursor = match.end()
    if text[cursor:].strip():
        segments.append(_Segment(
            text=text[cursor:],
            start=cursor,
            end=len(text),
        ))
    return segments or [_Segment(text=text, start=0, end=len(text))]


def chunk_text(
    text: str, suffix: str, max_chunk_size: int
) -> list[dict[str, object]]:
    """Chunk text using a strategy selected by file suffix."""
    normalized_suffix = suffix.lower()
    if normalized_suffix in _PYTHON_SUFFIXES:
        segments = _python_segments(text)
        language = "python"
    elif normalized_suffix in _MARKDOWN_SUFFIXES:
        segments = _markdown_segments(text)
        language = "markdown"
    else:
        segments = _generic_segments(text)
        language = "text"

    chunks: list[dict[str, object]] = []
    for segment in segments:
        for part in _split_by_size(segment, max_chunk_size):
            if not part.text.strip():
                continue
            chunks.append(
                {
                    "text": part.text,
                    "start_character_index": part.start,
                    "last_character_index": max(part.start, part.end - 1),
                    "start_line": _line_number(text, part.start),
                    "end_line": _line_number(text, part.end),
                    "language": language,
                    "symbol": part.symbol,
                    "heading": part.heading,
                }
            )
    return chunks


def _is_indexable(path: Path) -> bool:
    if any(part in _SKIPPED_DIRECTORIES for part in path.parts):
        return False
    return path.suffix.lower() in (
        _MARKDOWN_SUFFIXES | _PYTHON_SUFFIXES | _TEXT_SUFFIXES
    ) or not path.suffix


def index_directory(
    raw_path: Path,
    max_chunk_size: int,
    on_file: Callable[[Path], None] | None = None,
    on_files_discovered: Callable[[int], None] | None = None,
    previous_chunks: list[dict[str, object]] | None = None,
    previous_file_hashes: dict[str, str] | None = None,
    incremental: bool = False,
) -> IndexResult:
    """Build chunks, reusing unchanged file chunks when requested."""
    if not raw_path.is_dir():
        raise FileNotFoundError(f"raw directory not found: {raw_path}")

    files = sorted(
        path for path in raw_path.rglob("*")
        if path.is_file() and _is_indexable(path)
    )
    if on_files_discovered is not None:
        on_files_discovered(len(files))
    sources = {
        path.relative_to(raw_path).as_posix()
        for path in files
    }
    reuse_previous = (
        incremental
        and previous_chunks is not None
        and previous_file_hashes is not None
    )
    reusable_chunks = previous_chunks if previous_chunks is not None else []
    reusable_file_hashes = (
        previous_file_hashes if previous_file_hashes is not None else {}
    )
    chunks_by_source: dict[str, list[dict[str, object]]] = {}
    if reuse_previous:
        for chunk in reusable_chunks:
            source = chunk.get("source")
            if isinstance(source, str):
                chunks_by_source.setdefault(source, []).append(chunk)

    previous_ids = []
    if reuse_previous:
        for chunk in reusable_chunks:
            chunk_id = chunk.get("id")
            if isinstance(chunk_id, int) and not isinstance(chunk_id, bool):
                previous_ids.append(chunk_id)
    next_chunk_id = (
        max(previous_ids, default=-1) + 1 if reuse_previous else 0
    )
    file_hashes: dict[str, str] = {}
    skipped: list[str] = []
    reindexed_file_count = 0
    for file_path in files:
        if on_file is not None:
            on_file(file_path)
        try:
            content = file_path.read_bytes()
        except OSError as error:
            skipped.append(f"{file_path}: {error}")
            old_hash = (
                reusable_file_hashes.get(
                    file_path.relative_to(raw_path).as_posix()
                )
                if reuse_previous
                else None
            )
            if old_hash is not None:
                file_hashes[
                    file_path.relative_to(raw_path).as_posix()
                ] = old_hash
            else:
                chunks_by_source.pop(
                    file_path.relative_to(raw_path).as_posix(), None
                )
            continue
        relative_source = file_path.relative_to(raw_path).as_posix()
        file_hash = hashlib.sha256(content).hexdigest()
        file_hashes[relative_source] = file_hash
        if (
            reuse_previous
            and reusable_file_hashes.get(relative_source) == file_hash
        ):
            continue

        text = content.decode("utf-8", errors="replace")
        file_chunks: list[dict[str, object]] = []
        for chunk in chunk_text(text, file_path.suffix, max_chunk_size):
            file_chunks.append(
                {
                    "id": next_chunk_id,
                    "source": relative_source,
                    **chunk,
                }
            )
            next_chunk_id += 1
        chunks_by_source[relative_source] = file_chunks
        reindexed_file_count += 1

    chunks = [
        chunk
        for source in sorted(sources)
        for chunk in chunks_by_source.get(source, [])
    ]
    removed_file_count = (
        len(set(reusable_file_hashes) - sources)
        if reuse_previous
        else 0
    )
    return IndexResult(
        chunks=chunks,
        file_hashes=file_hashes,
        file_count=len(files),
        reindexed_file_count=reindexed_file_count,
        removed_file_count=removed_file_count,
        skipped=skipped,
    )
