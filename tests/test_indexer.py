"""Tests for source-aware indexing."""


from advanced_rag.indexer import chunk_text


def test_python_chunking_preserves_module_and_symbol_metadata() -> None:
    """Verify Python chunks retain module and symbol metadata."""
    chunks = chunk_text(
        "import os\n\nclass Runner:\n"
        "    def run(self):\n        return os.name\n",
        ".py",
        200,
    )

    assert [chunk["symbol"] for chunk in chunks] == ["module", "Runner"]
    assert all(chunk["language"] == "python" for chunk in chunks)


def test_markdown_chunking_splits_by_headings() -> None:
    """Verify Markdown chunks are split at heading boundaries."""
    chunks = chunk_text(
        "# Introduction\n\nOverview.\n\n## API\n\n`load_lora_adapter`\n",
        ".md",
        200,
    )

    assert [chunk["heading"] for chunk in chunks] == [
        "Introduction",
        "API",
    ]
    assert all(chunk["language"] == "markdown" for chunk in chunks)


def test_chunk_size_is_respected() -> None:
    """Verify fallback chunks do not exceed the configured size."""
    chunks = chunk_text("paragraph " * 20, ".txt", 25)

    assert chunks
    assert all(len(str(chunk["text"])) <= 25 for chunk in chunks)
