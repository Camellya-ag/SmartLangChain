"""HTTP helpers shared by model adapters."""
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from .exceptions import APIAuthenticationError, APIHTTPError, APIRateLimitError, APIServerError


def json_post_request(url: str, data: bytes, api_key: str, *, stream: bool = False) -> urllib.request.Request:
    """Build a request whose bearer credential is not copied on redirects."""
    headers = {"Content-Type": "application/json"}
    if stream:
        headers["Accept"] = "text/event-stream"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    # urllib's default redirect handler copies ordinary headers to the redirect
    # target, including across origins. Unredirected headers stay on this request.
    request.add_unredirected_header("Authorization", "Bearer " + api_key)
    return request


def _parse_retry_after(value) -> float | None:
    """Parse delta-seconds or an HTTP-date; a very large delay remains over any finite cap."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if value.isascii() and value.isdecimal():
        digits = value.lstrip("0") or "0"
        if len(digits) > 12:
            return float("inf")
        return float(int(digits))
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            return None
        return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def raise_http_error(error, service: str) -> None:
    """Close the response and raise a typed error without including response contents."""
    code = error.code
    retry_after = _parse_retry_after(error.headers.get("Retry-After")) if error.headers is not None else None
    error.close()
    if code in (401, 403):
        error_type = APIAuthenticationError
    elif code == 429:
        error_type = APIRateLimitError
    elif 500 <= code <= 599:
        error_type = APIServerError
    else:
        error_type = APIHTTPError
    raise error_type(code, service, retry_after=retry_after) from error
