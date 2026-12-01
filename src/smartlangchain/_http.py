"""HTTP helpers shared by model adapters."""
import urllib.request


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
