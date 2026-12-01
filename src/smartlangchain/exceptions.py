"""Typed API request errors for callers to handle selectively."""


class APIError(RuntimeError):
    """A remote model or embedding request failed."""


class APIConnectionError(APIError):
    """The API could not be reached or timed out."""


class APIHTTPError(APIError):
    """The API returned an unsuccessful HTTP response."""

    def __init__(self, status_code: int, service: str):
        self.status_code = status_code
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
