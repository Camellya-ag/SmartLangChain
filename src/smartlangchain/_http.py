"""HTTP helpers shared by model adapters."""
import urllib.request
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


def raise_http_error(error, service: str) -> None:
    """Close the response and raise a typed error without including response contents."""
    code = error.code
    error.close()
    if code in (401, 403):
        error_type = APIAuthenticationError
    elif code == 429:
        error_type = APIRateLimitError
    elif 500 <= code <= 599:
        error_type = APIServerError
    else:
        error_type = APIHTTPError
    raise error_type(code, service) from error
