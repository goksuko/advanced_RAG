"""Tests for the advanced-rag package entry point."""

from advanced_rag import main


def test_main(capsys) -> None:
    """Verify that the application entry point prints its greeting."""
    main()

    captured = capsys.readouterr()

    assert captured.out == "Hello from advanced-rag!\n"
