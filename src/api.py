"""Local HTTP API for querying an indexed corpus."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .searcher import (
    CliError,
    _answer_from_hits,
    _search_chunks_cached,
    load_index,
    positive_k,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_REQUEST_BYTES = 1_048_576


class ApiError(ValueError):
    """Represent an invalid HTTP API request."""


def query_index(
    payload: dict[str, Any],
    index_path: Path,
    include_answer: bool = False,
) -> dict[str, Any]:
    """Query an index and optionally include an answer from its results."""
    query = payload.get("query", "")
    if not isinstance(query, str):
        raise ApiError("query must be a string.")

    k = payload.get("k", 5)
    if isinstance(k, bool) or not isinstance(k, int):
        raise ApiError("k must be an integer.")
    retrieval_method = payload.get("retrieval_method", "bm25")
    if not isinstance(retrieval_method, str):
        raise ApiError("retrieval_method must be a string.")

    try:
        result_count = positive_k(k)
        hits = _search_chunks_cached(
            load_index(index_path),
            query,
            result_count,
            retrieval_method,
            index_path,
        )
    except CliError as error:
        raise ApiError(str(error)) from error

    response: dict[str, Any] = {"query": query, "results": hits}
    if include_answer:
        response["answer"] = _answer_from_hits(query, hits)
    return response


class ApiRequestHandler(BaseHTTPRequestHandler):
    """Handle JSON requests for the local retrieval API."""

    server: "ApiServer"

    def do_GET(self) -> None:
        """Return health information for the API."""
        if self.path != "/health":
            self._send_error(HTTPStatus.NOT_FOUND, "Endpoint not found.")
            return
        self._send_json(HTTPStatus.OK, {"status": "ok"})

    def do_POST(self) -> None:
        """Process a query or answer request."""
        if self.path not in ("/query", "/answer"):
            self._send_error(HTTPStatus.NOT_FOUND, "Endpoint not found.")
            return
        try:
            payload = self._read_payload()
            response = query_index(
                payload,
                self.server.index_path,
                include_answer=self.path == "/answer",
            )
        except ApiError as error:
            self._send_error(HTTPStatus.BAD_REQUEST, str(error))
            return
        self._send_json(HTTPStatus.OK, response)

    def log_message(self, format: str, *args: object) -> None:
        """Suppress request logging for the local API."""

    def _read_payload(self) -> dict[str, Any]:
        content_length = self.headers.get("Content-Length")
        try:
            length = int(content_length or "0")
        except ValueError as error:
            raise ApiError("Content-Length must be an integer.") from error
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ApiError(
                "Request body must be between 1 byte and 1 MiB."
            )
        try:
            raw_payload = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw_payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ApiError("Request body must contain valid JSON.") from error
        if not isinstance(payload, dict):
            raise ApiError("Request body must contain a JSON object.")
        return payload

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        self._send_json(status, {"error": message})

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ApiServer(ThreadingHTTPServer):
    """Serve the local API with a configured index path."""

    def __init__(self, address: tuple[str, int], index_path: Path) -> None:
        """Initialize the server and the index path used by its handlers."""
        super().__init__(address, ApiRequestHandler)
        self.index_path = index_path


def serve(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    index_path: str = "data/processed/index.json",
) -> None:
    """Run the local HTTP API until interrupted."""
    if not isinstance(port, int) or isinstance(port, bool):
        raise ApiError("port must be an integer.")
    if not 0 <= port <= 65535:
        raise ApiError("port must be between 0 and 65535.")
    with ApiServer((host, port), Path(index_path)) as server:
        print(f"Serving API at http://{host}:{server.server_port}")
        server.serve_forever()
