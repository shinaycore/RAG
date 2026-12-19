"""Application errors, mapped to HTTP status codes in app.py."""


class RAGError(Exception):
    """Base class for errors that should reach the user as a clean message."""

    status_code = 500


class MissingAPIKeyError(RAGError, ValueError):
    status_code = 400


class InvalidAPIKeyError(RAGError, PermissionError):
    status_code = 401


class LLMUnavailableError(RAGError, RuntimeError):
    status_code = 502


class DocumentLimitError(RAGError):
    status_code = 409
