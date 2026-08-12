from __future__ import annotations

import ipaddress
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx


class TransportPolicyError(RuntimeError):
    pass


def validate_public_https_url(url: str, *, allowed_hosts: set[str]) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise TransportPolicyError("only HTTPS source URLs are allowed")
    if parsed.username or parsed.password:
        raise TransportPolicyError("source URLs cannot contain credentials")
    host = (parsed.hostname or "").casefold()
    if not host or not any(host == item or host.endswith(f".{item}") for item in allowed_hosts):
        raise TransportPolicyError(f"source host {host or '<missing>'} is not allowlisted")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address and (address.is_private or address.is_loopback or address.is_link_local):
        raise TransportPolicyError("private and local network addresses are forbidden")
    return url


def safe_get(
    client: httpx.Client,
    url: str,
    *,
    allowed_hosts: set[str],
    accepted_mime: set[str],
    max_bytes: int = 10_000_000,
    max_redirects: int = 3,
) -> httpx.Response:
    current = validate_public_https_url(url, allowed_hosts=allowed_hosts)
    for _ in range(max_redirects + 1):
        response = client.get(current, follow_redirects=False)
        if response.is_redirect:
            location = response.headers.get("location")
            if not location:
                raise TransportPolicyError("redirect response omitted Location")
            current = validate_public_https_url(
                urljoin(current, location), allowed_hosts=allowed_hosts
            )
            continue
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").split(";", 1)[0].casefold()
        if content_type not in accepted_mime:
            raise TransportPolicyError(f"unexpected content type {content_type or '<missing>'}")
        content_length = response.headers.get("content-length")
        if (
            response.headers.get("content-encoding")
            and content_length
            and int(content_length) > max_bytes
        ):
            raise TransportPolicyError("compressed response exceeds byte cap")
        if len(response.content) > max_bytes:
            raise TransportPolicyError("decompressed response exceeds byte cap")
        return response
    raise TransportPolicyError("redirect limit exceeded")


def require_json_object(response: httpx.Response) -> dict[str, Any]:
    payload = response.json()
    if not isinstance(payload, dict):
        raise TypeError("source response must be a JSON object")
    return payload
