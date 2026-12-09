"""Reusable asynchronous HTTP client for the AI Engineering Lab."""

import asyncio

import httpx

from ai_lab.config import Settings, get_settings


class AIClient:
    """Make retry-enabled HTTP requests with application settings."""

    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize the client settings without opening a network connection."""
        self.settings = settings or get_settings()
        self.base_url = self.settings.api_base_url
        self.timeout = self.settings.api_timeout
        self.max_retries = self.settings.max_retries

    async def get(self, path: str) -> dict:
        """GET a JSON dictionary, retrying temporary HTTP failures."""
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
        ) as client:
            for attempt in range(self.max_retries):
                try:
                    response = await client.get(path)

                    if response.status_code in self.RETRYABLE_STATUS_CODES:
                        if attempt == self.max_retries - 1:
                            response.raise_for_status()

                        await asyncio.sleep(0.5 * (2**attempt))
                        continue

                    response.raise_for_status()
                    data = response.json()
                    if not isinstance(data, dict):
                        raise TypeError("Response JSON must be a dictionary")
                    return data

                except (httpx.TimeoutException, httpx.ConnectError):
                    if attempt == self.max_retries - 1:
                        raise

                    await asyncio.sleep(0.5 * (2**attempt))

        raise RuntimeError("HTTP request failed after retry attempts")
