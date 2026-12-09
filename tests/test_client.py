"""Tests for the asynchronous AI client using mocked HTTP responses."""

import httpx
import pytest

import ai_lab.client as client_module
from ai_lab.client import AIClient
from ai_lab.config import Settings

AsyncClientConstructor = httpx.AsyncClient


@pytest.fixture(autouse=True)
def disable_retry_delays(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace retry sleeps with a no-op so tests run without delays."""

    async def no_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(client_module.asyncio, "sleep", no_sleep)


def build_client(
    monkeypatch: pytest.MonkeyPatch,
    transport: httpx.MockTransport,
    max_retries: int = 3,
) -> AIClient:
    """Build a client with custom settings and an injected mock transport."""

    def async_client_with_transport(
        *,
        base_url: str,
        timeout: float,
    ) -> httpx.AsyncClient:
        return AsyncClientConstructor(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
        )

    monkeypatch.setattr(
        client_module.httpx,
        "AsyncClient",
        async_client_with_transport,
    )
    settings = Settings(
        api_base_url="https://test.example",
        api_timeout=1.0,
        max_retries=max_retries,
        api_key=None,
    )
    return AIClient(settings)


@pytest.mark.asyncio
async def test_get_returns_successful_json_dictionary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"message": "hello"})
    )
    client = build_client(monkeypatch, transport)

    result = await client.get("/greeting")

    assert result == {"message": "hello"}


@pytest.mark.asyncio
async def test_get_uses_the_requested_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    client = build_client(monkeypatch, httpx.MockTransport(handler))

    await client.get("/items/42")

    assert requested_paths == ["/items/42"]


@pytest.mark.asyncio
async def test_get_retries_http_503_then_returns_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"ready": True})

    client = build_client(monkeypatch, httpx.MockTransport(handler))

    result = await client.get("/status")

    assert result == {"ready": True}
    assert request_count == 2


@pytest.mark.asyncio
async def test_get_retries_read_timeout_then_returns_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            raise httpx.ReadTimeout("request timed out", request=request)
        return httpx.Response(200, json={"retried": True})

    client = build_client(monkeypatch, httpx.MockTransport(handler))

    result = await client.get("/timeout")

    assert result == {"retried": True}
    assert request_count == 2


@pytest.mark.asyncio
async def test_get_retries_connect_error_then_returns_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            raise httpx.ConnectError("connection failed", request=request)
        return httpx.Response(200, json={"connected": True})

    client = build_client(monkeypatch, httpx.MockTransport(handler))

    result = await client.get("/connect")

    assert result == {"connected": True}
    assert request_count == 2


@pytest.mark.asyncio
async def test_get_raises_http_error_after_retryable_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(503)

    client = build_client(
        monkeypatch,
        httpx.MockTransport(handler),
        max_retries=3,
    )

    with pytest.raises(httpx.HTTPStatusError) as error_info:
        await client.get("/unavailable")

    assert error_info.value.response.status_code == 503
    assert request_count == 3


@pytest.mark.asyncio
async def test_get_does_not_retry_http_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(404)

    client = build_client(monkeypatch, httpx.MockTransport(handler))

    with pytest.raises(httpx.HTTPStatusError) as error_info:
        await client.get("/missing")

    assert error_info.value.response.status_code == 404
    assert request_count == 1


@pytest.mark.asyncio
async def test_get_rejects_non_dictionary_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def response_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["not", "a", "dictionary"])

    client = build_client(
        monkeypatch,
        httpx.MockTransport(response_handler),
    )

    with pytest.raises(TypeError, match="Response JSON must be a dictionary"):
        await client.get("/list")
