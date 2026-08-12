import httpx
import pytest

from predict_trump.transport import (
    TransportPolicyError,
    safe_get,
    validate_public_https_url,
)


def test_transport_rejects_scheme_host_and_credentials() -> None:
    with pytest.raises(TransportPolicyError, match="HTTPS"):
        validate_public_https_url("http://govinfo.gov/test", allowed_hosts={"govinfo.gov"})
    with pytest.raises(TransportPolicyError, match="allowlisted"):
        validate_public_https_url("https://example.com/test", allowed_hosts={"govinfo.gov"})
    with pytest.raises(TransportPolicyError, match="credentials"):
        validate_public_https_url(
            "https://user:password@govinfo.gov/test", allowed_hosts={"govinfo.gov"}
        )


def test_transport_rejects_redirect_to_unapproved_host() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://example.com/escape"})

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(TransportPolicyError, match="allowlisted"),
    ):
        safe_get(
            client,
            "https://govinfo.gov/start",
            allowed_hosts={"govinfo.gov"},
            accepted_mime={"application/json"},
        )


def test_transport_rejects_mime_and_byte_cap() -> None:
    def wrong_mime(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, text="hello")

    with (
        httpx.Client(transport=httpx.MockTransport(wrong_mime)) as client,
        pytest.raises(TransportPolicyError, match="content type"),
    ):
        safe_get(
            client,
            "https://govinfo.gov/data",
            allowed_hosts={"govinfo.gov"},
            accepted_mime={"application/json"},
        )

    def oversized(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=b"x" * 11,
        )

    with (
        httpx.Client(transport=httpx.MockTransport(oversized)) as client,
        pytest.raises(TransportPolicyError, match="byte cap"),
    ):
        safe_get(
            client,
            "https://govinfo.gov/data",
            allowed_hosts={"govinfo.gov"},
            accepted_mime={"application/json"},
            max_bytes=10,
        )


def test_transport_rejects_malformed_content_length() -> None:
    def malformed(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json", "content-length": "not-a-number"},
            content=b"{}",
        )

    with (
        httpx.Client(transport=httpx.MockTransport(malformed)) as client,
        pytest.raises(TransportPolicyError, match="Content-Length"),
    ):
        safe_get(
            client,
            "https://govinfo.gov/data",
            allowed_hosts={"govinfo.gov"},
            accepted_mime={"application/json"},
        )
