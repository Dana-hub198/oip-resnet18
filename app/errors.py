"""HTTP-agnostic error type used across the service layer."""

from __future__ import annotations

__all__ = ["OIPError", "BadRequest", "NotFound", "NotReady", "Unavailable"]


class OIPError(Exception):
    """An error that maps onto the Open Inference Protocol error object.

    ``{"error": "<message>"}`` with an HTTP status code (400 by default).
    """

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


class BadRequest(OIPError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class NotFound(OIPError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=404)


class NotReady(OIPError):
    """503: the model is not loaded (yet) - the readiness probe must fail."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503)


class Unavailable(OIPError):
    """503: an external dependency (the feature store) cannot be used."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503)
