"""Typed API request errors for callers to handle selectively."""
import math


class APIError(RuntimeError):
    """A remote model or embedding request failed."""


class APIConnectionError(APIError):
    """The API connection failed, timed out, or was interrupted."""


class APIHTTPError(APIError):
    """The API returned an unsuccessful HTTP response."""

    def __init__(self, status_code: int, service: str, *, retry_after: float | None = None):
        if retry_after is not None:
            if isinstance(retry_after, bool) or not isinstance(retry_after, (int, float)) or retry_after < 0:
                raise ValueError("retry_after must be nonnegative or None")
            try:
                retry_after = float(retry_after)
            except OverflowError:
                retry_after = float("inf")
            if math.isnan(retry_after):
                raise ValueError("retry_after must not be NaN")
        self.status_code = status_code
        self.retry_after = retry_after
        super().__init__(f"{service} API returned HTTP {status_code}")


class APIAuthenticationError(APIHTTPError):
    """Authentication or authorization was rejected (401 or 403)."""


class APIRateLimitError(APIHTTPError):
    """The API returned HTTP 429."""


class APIServerError(APIHTTPError):
    """The API returned a server-side HTTP error (5xx)."""


class ModelResponseError(ValueError):
    """A chat model response was invalid, incomplete, or not a text answer."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"Invalid or incomplete model response: {reason}")
